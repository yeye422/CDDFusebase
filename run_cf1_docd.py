"""CF1 dual-objective collaborative descent with matched CF1-FT screening."""

import argparse
from contextlib import contextmanager
import csv
from itertools import islice
import os
from pathlib import Path
import time
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import torch

import rjrf_evaluation as evaluation
import run_rjrf_frozen as ft
from dcfd_losses import DCFDLoss
from e2_rjrf import reconstruction_terms
from run_cf1_ft_attribution import PROBE_SCALES, optical_probe
from run_dcfd_frozen import atomic_write, device_identity, require_unchanged, snapshot, source_pair
from run_dpca_sourcewise import SOURCE_FIELDS
from run_e2_aspr_pilot import summarize, write_csv
from run_e2_matched_no_pac import register_many
from run_e2_source_interval_val import read_metric_rows
from run_qxs_reference_test1000 import MANIFEST, read_json, write_json
from run_rjrf_v2 import control_checkpoint, cuda_device, result_path as archived_result_path
from run_tr0_factorial import write_history
from train_direct_fusion import DirectFusionLosses, set_seed, sha256_file
from utils.fusion_metrics import DEFAULT_PROFILE


ARM = "CF1-DOCD"
GROUP = "QXS-CF1-DOCD-V1-SEED42"
ROOT = Path("models/e2_cf1_docd_v1/seed42")
OUTPUT = Path("test_result/e2_cf1_docd_v1/val200/offset200")
NORM_FLOOR, BISECTOR_FLOOR = 1e-12, 1e-3
UPDATE_FIELDS = ("update", "status", "mode", "fusion_loss", "optical_loss", "amp_scale", "fusion_l2", "optical_l2",
                 "gradient_cosine", "proposed_l2", "proposed_dot_fusion", "proposed_dot_optical", "clipped_l2",
                 "adamw_step_l2", "adamw_dot_fusion", "adamw_dot_optical")


def collaborative_direction(gf, go):
    """Combine the unscaled, accumulated FP32 gradients in the full parameter space."""
    f, o = gf.double(), go.double()
    nf, no = f.norm(), o.norm()
    if nf <= NORM_FLOOR:
        return torch.zeros_like(gf), "fusion_near_zero", None
    if no <= NORM_FLOOR:
        return gf, "optical_near_zero", None
    uf, uo = f / nf, o / no
    cosine = float((uf @ uo).clamp(-1, 1))
    total = uf + uo
    length = total.norm()
    if length <= BISECTOR_FLOOR:
        return gf, "near_antiparallel", cosine
    return (nf * total / length).to(gf.dtype), "collaborative", cosine


def flatten(tensors):
    return torch.cat([value.detach().reshape(-1) for value in tensors])


def apply_update(parameters, accumulated, optimizer, scaler, journal):
    first, second = (flatten(values) for values in accumulated)
    amp_scale = scaler.get_scale()
    journal["amp_scale"] = amp_scale
    good = [bool(vector.isfinite().all()) for vector in (first, second)]
    if not all(good):
        if not scaler.is_enabled():
            raise FloatingPointError("Non-finite accumulated DOCD gradient in FP32/BF16")
        # Run the standard AMP overflow path on an offending tape so AdamW
        # is skipped and GradScaler updates its scale.
        for parameter, grad in zip(parameters, accumulated[good.index(False)]):
            parameter.grad = grad
        scaler.unscale_(optimizer)
        scaler.step(optimizer)
        scaler.update()
        journal.update(status="amp_skipped", mode="nonfinite_fusion" if not good[0] else "nonfinite_optical")
        return False

    gf, go = first / amp_scale, second / amp_scale
    direction, mode, cosine = collaborative_direction(gf, go)
    journal.update(mode=mode, fusion_l2=float(gf.double().norm()), optical_l2=float(go.double().norm()),
                   gradient_cosine=cosine, proposed_l2=float(direction.double().norm()),
                   proposed_dot_fusion=float(direction.double() @ gf.double()),
                   proposed_dot_optical=float(direction.double() @ go.double()))
    scaled = direction * amp_scale
    for parameter, grad in zip(parameters, scaled.split([p.numel() for p in parameters])):
        parameter.grad = grad.reshape_as(parameter)
    scaler.unscale_(optimizer)
    if not scaled.isfinite().all():
        if not scaler.is_enabled():
            raise FloatingPointError("Non-finite merged DOCD gradient")
        scaler.step(optimizer)
        scaler.update()
        journal["status"] = "amp_skipped"
        return False
    norm = torch.nn.utils.clip_grad_norm_(parameters, ft.CLIP, error_if_nonfinite=True)
    before = flatten(parameters)
    scaler.step(optimizer)
    scaler.update()
    actual_descent = (before - flatten(parameters)).double()
    if not actual_descent.isfinite().all():
        raise FloatingPointError("AdamW produced non-finite parameters")
    journal.update(status="updated", clipped_l2=float(norm.clamp(max=ft.CLIP)),
                   adamw_step_l2=float(actual_descent.norm()), adamw_dot_fusion=float(actual_descent @ gf.double()),
                   adamw_dot_optical=float(actual_descent @ go.double()))
    return True


def train_updates(model, batches, device, config, optimizer, scaler, journal, *, attempts, target, accumulation):
    ft.train_mode(model, warmup=False)
    original, structure = DirectFusionLosses().to(device), DCFDLoss().to(device)
    parameters = tuple(p for group in optimizer.param_groups for p in group["params"])
    precision = config["precision"]
    totals = np.zeros(2, dtype=np.float64)
    group_losses = np.zeros_like(totals)
    successful, processed = 0, 0
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    optimizer.zero_grad(set_to_none=True)
    for i, batch in enumerate(islice(batches, attempts * accumulation), start=1):
        o, s, valid = [tensor.to(device, non_blocking=True) for tensor in batch[:3]]
        with torch.autocast(device.type, dtype=ft.DTYPES[precision], enabled=precision != "fp32"):
            with torch.no_grad():
                encoded = model.encode_pair(o, s)
            terms, _ = reconstruction_terms(model, o, s, encoded)
        lf, _, _ = original.fusion(o, s, terms.raw, valid, config["gradient_weight"])
        lo = optical_probe(structure, terms.fused, o)
        values = torch.stack((lf.detach(), lo.detach()))
        if not values.isfinite().all():
            raise FloatingPointError("Non-finite DOCD forward loss")
        gf = torch.autograd.grad(scaler.scale(lf / accumulation), parameters, retain_graph=True)
        go = torch.autograd.grad(scaler.scale(lo / accumulation), parameters)
        if (i - 1) % accumulation == 0:
            accumulated = tuple(tuple(grad.detach().float() for grad in tape) for tape in (gf, go))
            group_losses.fill(0.)
        else:
            for buffer, tape in zip(accumulated, (gf, go)):
                for total, grad in zip(buffer, tape):
                    total.add_(grad.detach())
        scalars = values.cpu().numpy()
        totals += scalars
        group_losses += scalars / accumulation
        processed += o.shape[0]
        if i % accumulation:
            continue
        row = dict(update=i // accumulation, fusion_loss=float(group_losses[0]), optical_loss=float(group_losses[1]))
        journal.append(row)
        successful += int(apply_update(parameters, accumulated, optimizer, scaler, row))
        optimizer.zero_grad(set_to_none=True)
        if row["update"] == 1 or row["update"] % 100 == 0:
            print(f"DOCD updates {row['update']}/{attempts}: {successful}/{target} effective", flush=True)
        if successful == target:
            break
    if not journal or successful != target or successful / len(journal) < ft.MIN_EFFECTIVE:
        raise FloatingPointError(f"DOCD completed {successful}/{target} effective updates, with {len(journal)} attempted")
    updated = [row for row in journal if row["status"] == "updated"]
    joint = [row for row in updated if row["mode"] == "collaborative"]
    cosines = [row["gradient_cosine"] for row in updated if row["gradient_cosine"] is not None]
    return dict(train_loss=float(totals[0] / i), optical_loss=float(totals[1] / i), samples=processed,
                successful_updates=successful, attempted_updates=len(journal), collaborative_updates=len(joint),
                negative_gradient_cosine_updates=sum(value < 0 for value in cosines),
                mean_gradient_cosine=float(np.mean(cosines)) if cosines else None,
                proposed_joint_descent_updates=sum(row["proposed_dot_fusion"] > 0 and row["proposed_dot_optical"] > 0 for row in updated),
                adamw_joint_descent_updates=sum(row["adamw_dot_fusion"] > 0 and row["adamw_dot_optical"] > 0 for row in updated),
                seconds=time.perf_counter() - started, peak_memory_mib=torch.cuda.max_memory_allocated(device) / 2**20)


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
    parent, base, splits = ft.inputs()
    control_path = ft.ROOT / "config.json"
    control = read_json(control_path)
    if control["precision"] not in ft.DTYPES or any(control.get(key) != value for key, value in base.items()):
        raise ValueError("The archived CF1-FT setup differs from the intended control")
    source_names = (*ft.SOURCES, "dcfd_losses.py", "run_cf1_ft_attribution.py", "run_rjrf_v2.py", Path(__file__).name)
    protocol = dict(control, control_config_sha256=sha256_file(control_path), arm=ARM, warmup_count=0, max_warmup_steps=0,
                    objective="global_accumulated_normalized_bisector_with_fusion_norm", optical_scales=list(PROBE_SCALES),
                    norm_floor=NORM_FLOOR, bisector_floor=BISECTOR_FLOOR, device=device_identity(device),
                    source_sha256={str(name): sha256_file(Path(name)) for name in source_names})
    return parent, protocol, splits


def config_digest(protocol):
    path = ROOT / "config.json"
    if not path.is_file():
        atomic_write(path, lambda temp: write_json(temp, protocol))
    if read_json(path) != protocol:
        raise ValueError(f"Preserve existing DOCD run with different configuration: {path}")
    return sha256_file(path)


def checkpoint(epoch):
    return ROOT / f"epoch_{epoch:03d}.pth"


def update_log(epoch):
    return ROOT / f"updates_{epoch:03d}.csv"


def load_saved(epoch, config, digest):
    path = checkpoint(epoch)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if ((state["arm"], state["epoch"], state["config_sha256"]) != (ARM, epoch, digest)
            or [row["epoch"] for row in state["history"]] != list(range(1, epoch + 1))):
        raise ValueError(f"Incompatible DOCD checkpoint: {path}")
    for row in state["history"]:
        control, baseline = control_checkpoint(row["epoch"], config)
        target = baseline["history"][-1]["successful_updates"]
        if (row["cf1_ft_sha256"] != sha256_file(control) or row["successful_updates"] != target
                or row["updates_sha256"] != sha256_file(update_log(row["epoch"]))):
            raise ValueError(f"Mismatched update log or CF1-FT budget: {path}")
    return state


def write_updates(path, journal):
    write_csv(path, UPDATE_FIELDS, ([row.get(name) for name in UPDATE_FIELDS] for row in journal))


def train(epochs, parent, config, digest, train_pairs, device):
    controls = {epoch: control_checkpoint(epoch, config) for epoch in range(1, epochs + 1)}
    existing = sorted(ROOT.glob("epoch_*.pth"))
    if len(existing) > 2 or existing != [checkpoint(epoch) for epoch in range(1, len(existing) + 1)]:
        raise ValueError("Unexpected DOCD checkpoint sequence")
    set_seed(ft.SEED)
    model = ft.make_model(ft.CONTROL, parent).to(device)
    frozen = snapshot(model, ft.FROZEN)
    optimizer, scaler = ft.optimizer_for(model, config["precision"])
    history = []
    if existing:
        state = load_saved(len(existing), config, digest)
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        ft.restore_rng(state["rng"], device)
        history = state["history"]
    require_unchanged(frozen, model)
    for epoch in range(len(history) + 1, epochs + 1):
        reference, baseline = controls[epoch]
        target = baseline["history"][-1]["successful_updates"]
        attempts = baseline["history"][-1]["attempted_updates"]
        seed = ft.SEED + epoch
        set_seed(seed)
        batches = iter(ft.loader(train_pairs, config, seed, device))
        journal = []
        try:
            scores = train_updates(model, batches, device, config, optimizer, scaler, journal, attempts=attempts,
                                   target=target, accumulation=config["accumulation"])
        except (FloatingPointError, RuntimeError):
            write_updates(ROOT / f"updates_{epoch:03d}_failed_{uuid4().hex}.csv", journal)
            raise
        tail = sum(len(batch[0]) for batch in batches)
        if scores["samples"] + tail != config["train_count"]:
            raise ValueError("DOCD did not traverse the matched train8000 sequence")
        require_unchanged(frozen, model)
        log = update_log(epoch)
        atomic_write(log, lambda temp: write_updates(temp, journal), replace=True)
        history.append(dict(epoch=epoch, **scores, scheduled_samples=scores["samples"] + tail, samples_after_update_cap=tail,
                            cf1_ft_sha256=sha256_file(reference), updates_sha256=sha256_file(log)))
        payload = dict(arm=ARM, epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(),
                       scaler=scaler.state_dict(), config_sha256=digest, rng=ft.capture_rng(device), history=history)
        atomic_write(checkpoint(epoch), lambda temp: torch.save(payload, temp))
        print(f"DOCD epoch {epoch}: {scores['adamw_joint_descent_updates']}/{target} AdamW joint-descent steps", flush=True)
    path = ROOT / "history.csv"
    write_history(path, history)
    entries = []
    for row in history:
        epoch = row["epoch"]
        item = checkpoint(epoch)
        entry = f"{GROUP}-TRAIN-E{epoch:02d}"
        keys = ("train_loss", "optical_loss", "successful_updates", "adamw_joint_descent_updates")
        entries.append(dict(id=entry, comparable_group=entry, method=ARM, task="training", status="training_complete",
            dataset="QXS-SAROPT", split="train", offset=0, sample_count=row["scheduled_samples"],
            checkpoint=item.as_posix(), checkpoint_sha256=sha256_file(item), parent_checkpoint=ft.PARENT.as_posix(),
            parent_checkpoint_sha256=config["parent_checkpoint_sha256"], split_manifest=MANIFEST.as_posix(),
            split_manifest_sha256=config["split_manifest_sha256"], result_dir=ROOT.as_posix(),
            metadata_path=(ROOT / "config.json").as_posix(), metric_profile="docd_train_objectives", output_policy="float_loss",
            metrics={key: row[key] for key in keys}, metric_source=dict(type="csv_row", path=path.as_posix(),
                                    match={"epoch": str(epoch)}, columns={key: key for key in keys})))
    register_many(entries)


def archived_scores(epoch, ids, paths, hashes, config):
    folder = archived_result_path(epoch)
    meta_path = folder / "run_metadata.json"
    if not meta_path.is_file():
        return {}, {}
    meta = read_json(meta_path)
    expected = dict(split="val", offset=200, scene_ids=ids, split_manifest_sha256=config["split_manifest_sha256"],
                    metric_profile=DEFAULT_PROFILE, output_policy=evaluation.POLICY, inference_precision="fp32")
    arms = (evaluation.BASELINE, ft.CONTROL)
    if (any(meta[key] != value for key, value in expected.items()) or
            any(meta["checkpoint_hashes"][arm] != hashes[arm] or meta["checkpoints"][arm] != paths[arm].as_posix() for arm in arms)
            or any(meta["source_sha256"].get(name) != config["source_sha256"][name] for name in ft.EVALUATOR_FILES)):
        raise ValueError(f"Existing CF1-FT archive differs from the DOCD evaluation protocol: {folder}")
    evidence = {meta_path.as_posix(): sha256_file(meta_path)}
    result = {}
    for arm in arms:
        scores, details = (folder / arm / name for name in ("metrics.csv", "diagnostics.csv"))
        raw = read_metric_rows(scores, ids)
        with details.open(newline="", encoding="utf-8-sig") as file:
            rows = list(csv.DictReader(file))
        if [row["image"] for row in rows] != ids:
            raise ValueError(f"Unexpected archived CF1-FT source metric order: {details}")
        result[arm] = {scene: (score[0], tuple(float(row[key]) for key in SOURCE_FIELDS),
                               tuple(float(row[key]) if row.get(key) else None for key in evaluation.DIAGNOSTICS))
                       for scene, score, row in zip(ids, raw, rows)}
        evidence.update({path.as_posix(): sha256_file(path) for path in (scores, details)})
    return result, evidence


def validate(epoch, parent, config, digest, val_pairs, device):
    pairs = val_pairs[200:400]
    ids = [pair[0].stem for pair in pairs]
    if len(ids) != 200:
        raise ValueError("Expected val200 at offset 200")
    reference, control = control_checkpoint(epoch, config)
    state = load_saved(epoch, config, digest)
    paths = {evaluation.BASELINE: ft.PARENT, ft.CONTROL: reference, ARM: checkpoint(epoch)}
    hashes = {arm: sha256_file(path) for arm, path in paths.items()}
    cache, evidence = archived_scores(epoch, ids, paths, hashes, config)
    protocol = dict(split="val", offset=200, scene_ids=ids, inference_precision="fp32", epoch=epoch,
                    checkpoints={arm: path.as_posix() for arm, path in paths.items()}, checkpoint_hashes=hashes,
                    config_sha256=digest, split_manifest=MANIFEST.as_posix(), split_manifest_sha256=config["split_manifest_sha256"],
                    metric_profile=DEFAULT_PROFILE, output_policy=evaluation.POLICY, device=device_identity(device),
                    source_sha256=config["source_sha256"], archived_scores=evidence,
                    successful_updates_by_epoch=[row["successful_updates"] for row in state["history"]])
    output = OUTPUT / f"epoch_{epoch:03d}"
    if output.exists():
        if read_json(output / "run_metadata.json") != protocol:
            raise FileExistsError(f"Preserve existing DOCD evaluation: {output}")
    else:
        work = output.with_name(f".{output.name}-pending-{uuid4().hex}")
        work.mkdir(parents=True)
        rows, efficiency = {}, {}
        weights = {evaluation.BASELINE: parent, ft.CONTROL: control["model"], ARM: state["model"]}
        for arm in paths:
            (work / arm).mkdir()
            model = None if arm in cache else ft.make_model(ft.CONTROL, weights[arm])
            rows[arm], efficiency[arm] = evaluation.infer(arm, model, pairs, device, cache.get(arm, {}))
        contrasts = ((evaluation.BASELINE, ft.CONTROL), (evaluation.BASELINE, ARM), (ft.CONTROL, ARM))
        scores = summarize(work, ids, rows, contrasts, diagnostic_fields=evaluation.DIAGNOSTICS, source_metrics=SOURCE_FIELDS)
        with patch.object(evaluation, "CANDIDATE", ARM):
            evaluation.assess(work, ids, rows, scores)
        report_path = work / "screening.json"
        report = read_json(report_path)
        absolute = report["absolute"][ARM]["passed"]
        incremental = report["architecture_increments"][ft.CONTROL]["passed"]
        report.update(passed=absolute, matched_cf1_ft_increment_passed=incremental,
                      decision="passes_absolute_gate" if absolute else "below_absolute_gate",
                      optimization_increments=report.pop("architecture_increments"))
        write_json(report_path, report)
        write_json(work / "run_metadata.json", protocol)
        write_json(work / "efficiency.json", efficiency)
        work.rename(output)
    summary = output / "registry_metrics.json"
    scores = read_json(summary)
    group = f"{GROUP}-VAL200-OFFSET200-E{epoch:02d}-REF-FMI"
    register_many([dict(id=f"{group}-{arm}", comparable_group=group, dataset="QXS-SAROPT", split="val", offset=200,
        sample_count=200, task="fusion", method=arm, status="development_validation", result_dir=(output / arm).as_posix(),
        metadata_path=(output / "run_metadata.json").as_posix(), checkpoint=paths[arm].as_posix(), checkpoint_sha256=hashes[arm],
        split_manifest=MANIFEST.as_posix(), split_manifest_sha256=config["split_manifest_sha256"], metric_profile=DEFAULT_PROFILE,
        output_policy=evaluation.POLICY, metrics=score, metric_source=dict(type="json_paths", path=summary.as_posix(),
                                                    paths={name: [arm, name] for name in score})) for arm, score in scores.items()])
    print(f"DOCD screening: {output / 'screening.json'}", flush=True)


def smoke(parent, config, pair, device):
    set_seed(ft.SEED)
    model = ft.make_model(ft.CONTROL, parent).to(device)
    frozen = snapshot(model, ft.FROZEN)
    optimizer, scaler = ft.optimizer_for(model, config["precision"])
    if scaler.is_enabled():
        scaler = torch.amp.GradScaler("cuda", init_scale=1024.)
    o, s = source_pair(pair, device)[-1]
    journal = []
    train_updates(model, [(o, s, (s > config["invalid_threshold"] / 255).float())], device, config,
                  optimizer, scaler, journal, attempts=1, target=1, accumulation=1)
    require_unchanged(frozen, model)
    row = journal[0]
    if (row["mode"] != "collaborative" or row["proposed_dot_fusion"] <= 0 or row["proposed_dot_optical"] <= 0
            or row["adamw_step_l2"] <= 0 or not np.isclose(row["fusion_l2"], row["proposed_l2"], rtol=1e-6)):
        raise AssertionError(f"Unexpected DOCD smoke step: {row}")
    print(f"DOCD smoke scene {pair[0].stem}: {row}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    for name in ("smoke", "train", "validate"):
        command = commands.add_parser(name)
        command.add_argument("--device", choices=("cuda",), default="cuda")
        if name == "train":
            command.add_argument("--epochs", type=int, choices=(1, 2), default=1)
        if name == "validate":
            command.add_argument("--epoch", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    device = cuda_device()
    parent, protocol, splits = inputs(device)
    if args.stage == "smoke":
        smoke(parent, protocol, splits["val"][200], device)
        return
    with run_lock():
        digest = config_digest(protocol)
        if args.stage == "train":
            train(args.epochs, parent, protocol, digest, splits["train"], device)
        else:
            validate(args.epoch, parent, protocol, digest, splits["val"], device)


if __name__ == "__main__":
    main()
