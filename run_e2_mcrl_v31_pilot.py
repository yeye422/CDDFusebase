"""Matched MCRL-V3.1 pilot with pre-training and extension gates."""

import argparse
import hashlib
import math
import random
from pathlib import Path
from statistics import median
from uuid import uuid4

import numpy as np
import torch

import e2_mcrl_v31_diagnostics as diagnostics
import run_e2_mcrl_pilot as v1
import run_e2_mcrl_v2_pilot as v2
from e2_mcrl_v31_loss import LOSS_FIELDS, MCRLV31Loss, training_objective
from run_e2_aspr_pilot import write_csv
from run_e2_drpr_pilot import archived_controls, register_many_safely
from run_qxs_reference_test1000 import read_json, write_json
from train_direct_fusion import DirectFusionLosses, sha256_file

ARMS = ("V3.1-A", "V3.1-AR", "V3.1-R")
MODEL_ROOT = Path("models/e2_mcrl_v31/seed42")
CALIBRATION = MODEL_ROOT / "calibration.json"
OUTPUT, GROUP = diagnostics.OUTPUT, diagnostics.GROUP
OBJECTIVES = ("I", "G", "sat", "A", "C")
ALIGNMENTS = (("A", "sat"), ("A", "I"), ("A", "C"), ("A", "G"), ("C", "I"))
TRAIN_FIELDS = ("L_total", "L_I", "L_G", *LOSS_FIELDS)


def training_protocol(config):
    parent = v2.protocol_for(config)
    if config["dataset_config"]["invalid_threshold"] != 0:
        raise ValueError("V3.1 requires the frozen SAR invalid threshold 0")
    sources = ("run_e2_mcrl_v31_pilot.py", "e2_mcrl_v31_loss.py", "e2_mcrl_v31_diagnostics.py",
               "e2_mcrl_v31_evaluation.py")
    return dict(matched_training=config, v2_inherited=parent, lambda_r=v2.REL_WEIGHT, gradient_weight=10.,
                source_sha256={name: sha256_file(Path(name)) for name in sources},
                v2_calibration_sha256=sha256_file(v2.CALIBRATION), continuation_seed="42 + epoch - 1")


def p0_selection():
    result = OUTPUT / "p0_probe"
    record = read_json(result / "run_metadata.json")
    checks = read_json(result / "result_checksums.json")
    for key, digest in checks.items():
        if sha256_file(result / key) != digest:
            raise ValueError(f"P0 probe artifact checksum mismatch: {key}")
    if (record["v31_diagnostics_sha256"] != sha256_file(Path("e2_mcrl_v31_diagnostics.py")) or
        record["v31_loss_sha256"] != sha256_file(Path("e2_mcrl_v31_loss.py")) or
        record["diagnostic_summary_sha256"] != sha256_file(OUTPUT / "p0_diagnostics/summary.json") or
        record["split_manifest_sha256"] != sha256_file(diagnostics.common.reference.MANIFEST) or
        record["checkpoints"][diagnostics.H]["checkpoint_sha256"] != v2.epoch_record(diagnostics.H, 1)["checkpoint_sha256"]):
        raise ValueError("P0 decision uses another implementation, split or V2-H checkpoint")
    selected = read_json(result / "screening.json")["selected_arms"]
    if len(selected) > 2 or len(set(selected)) != len(selected) or any(arm not in ARMS for arm in selected):
        raise ValueError("Unexpected P0 arm selection")
    return selected, checks["screening.json"]


def forward(model, batch, device, original, relation, *, amplitude, coordinate, stats=False):
    o, s, valid = (x.to(device, non_blocking=True) for x in batch[:3])
    with torch.autocast(device.type, dtype=torch.bfloat16):
        f = model(o, s)
    _, intensity, gradient = original.fusion(o, s, f, valid, 10.)
    losses, rates = relation(f, o, s, valid, amplitude_grad=amplitude, coord_grad=coordinate, diagnostics=stats)
    return intensity, gradient, losses, rates, f


def calibration_batches(state, config, pairs, device):
    locked = read_json(v2.CALIBRATION)["batches"]
    v1.matched.trainer.set_seed(42)
    model, groups = v1.matched.make_training_model(state, device)
    model.train()
    groups = {g["group_name"]: g["params"] for g in groups}
    core = tuple(p for name in v1.CORE for p in groups[name])
    lengths = [sum(p.numel() for p in groups[name]) for name in v1.CORE]
    original, relation = DirectFusionLosses().to(device), MCRLV31Loss().to(device)
    accum = config["accumulation_steps"]
    for index, batch in enumerate(v1.loader(pairs[:32], config)):
        if index % accum == 0:
            values, ids, hashes = {name: None for name in OBJECTIVES}, [], []
        i, g, losses, _, _ = forward(model, batch, device, original, relation, amplitude=True, coordinate=True)
        ids.extend(batch[3])
        hashes.append(hashlib.sha256(torch.stack(batch[:3]).numpy().tobytes()).hexdigest())
        objectives = (i, g, losses["L_sat"], losses["L_A"], losses["L_I_coord"])
        v1.checked(objectives, batch[3])
        for key, scalar in zip(OBJECTIVES, objectives):
            grads = v1.vectors(torch.autograd.grad(scalar, core, retain_graph=key != "C")) / accum
            values[key] = grads if values[key] is None else values[key] + grads
        if (index + 1) % accum == 0:
            expected = locked[index // accum]
            if (ids, hashes) != (expected["scene_ids"], expected["microbatch_sha256"]):
                raise ValueError(f"Calibration microbatches differ from V2: {ids}")
            locations = {"core": values}
            locations.update({name: {key: vec.split(lengths)[pos] for key, vec in values.items()}
                              for pos, name in enumerate(v1.CORE)})
            stats = {}
            for name, vectors in locations.items():
                norms = {key: float(vec.norm()) for key, vec in vectors.items()}
                cosines = {f"cos_{a}_{b}": float(vectors[a].dot(vectors[b])) / (norms[a] * norms[b])
                           if norms[a] and norms[b] else None for a, b in ALIGNMENTS}
                if not all(math.isfinite(value) for value in (*norms.values(), *cosines.values()) if value is not None):
                    raise FloatingPointError(f"Non-finite accumulated gradients: {ids} ({name})")
                stats[name] = dict(norms=norms, cosines=cosines)
            yield dict(scene_ids=ids, microbatch_sha256=hashes, locations=stats)


def load_calibration(protocol):
    record = read_json(OUTPUT / "calibration/summary.json")
    if record["protocol"] != protocol or record["protocol_sha256"] != v1.digest(protocol):
        raise ValueError("V3.1 calibration uses a different protocol")
    if not CALIBRATION.exists():
        CALIBRATION.parent.mkdir(parents=True, exist_ok=True)
        temp = CALIBRATION.with_name(f".calibration-{uuid4().hex}.json")
        write_json(temp, record)
        temp.rename(CALIBRATION)
    if read_json(CALIBRATION) != record:
        raise ValueError("Frozen V3.1 calibration differs from its diagnostic summary")
    return record


def calibrate(state, config, pairs, device, protocol):
    selected, p0_sha = p0_selection()
    if not selected:
        raise ValueError("P0 did not authorize training")
    root = OUTPUT / "calibration"
    if not root.exists():
        work = v1.pending(root)
        try:
            batches = list(calibration_batches(state, config, pairs, device))
        except (FloatingPointError, ValueError) as error:
            write_json(work / "failure.json", dict(error=str(error), protocol=protocol))
            raise
        if len(batches) != 4:
            raise ValueError("Expected four effective calibration batches")
        core = [row["locations"]["core"]["norms"] for row in batches]
        ratios = [row["I"] / (row["A"] + 1e-12) for row in core]
        weight = .5 * median(ratios)
        accepted = all(row["A"] >= 1e-10 for row in core) and math.isfinite(weight) and 0 < weight <= 1000.
        strength = median(row["C"] / (row["I"] + 1e-12) for row in core)
        norms, alignments = [], []
        for idx, batch in enumerate(batches, 1):
            for loc, row in batch["locations"].items():
                n = row["norms"]
                norms.append((idx, loc, *n.values(), n["A"] / (n["I"] + 1e-12),
                              n["C"] / (n["I"] + 1e-12), weight * n["A"] / (n["I"] + 1e-12)))
                alignments.append((idx, loc, *row["cosines"].values()))
        write_csv(work / "gradient_norms.csv", ("batch", "location", *OBJECTIVES, "A_over_I", "C_over_I", "weighted_A_over_I"), norms)
        write_csv(work / "gradient_alignment.csv", ("batch", "location", *(f"cos_{a}_{b}" for a, b in ALIGNMENTS)), alignments)
        write_json(work / "summary.json", dict(protocol=protocol, protocol_sha256=v1.digest(protocol), git_head=v1.code_version(),
                       selected_arms=selected, p0_screening_sha256=p0_sha, amplitude_accepted=accepted, lambda_a=weight,
                       median_coord_over_original=strength, radiometric_risk=not .6 <= strength <= 1.5, batches=batches))
        work.rename(root)
    record = load_calibration(protocol)
    if record["p0_screening_sha256"] != p0_sha:
        raise ValueError("Calibration does not match P0 decision")
    print(f"lambda_a={record['lambda_a']:.10g}, amplitude_ok={record['amplitude_accepted']}, "
          f"C/I={record['median_coord_over_original']:.6g}, radiometric_risk={record['radiometric_risk']}", flush=True)


def epoch_folder(arm, epoch):
    folder = MODEL_ROOT / arm
    return folder if epoch == 1 else folder / "round_002"


def epoch_record(arm, epoch):
    folder = epoch_folder(arm, epoch)
    record = read_json(folder / "run_metadata.json")
    expected = folder / f"epoch_{epoch:03d}.pth"
    if (record["arm"], record["epoch"], record["checkpoint"], record["protocol_sha256"],
        record["metrics"]["cumulative_updates"]) != (arm, epoch, expected.as_posix(), v1.digest(record["protocol"]), epoch * 1000):
        raise ValueError(f"Invalid V3.1 checkpoint metadata: {folder}")
    v1.matched.verified_checkpoint(expected, record["checkpoint_sha256"])
    return record


def arm_weights(arm, calibration, allow_risk):
    amp, coordinate = arm != "V3.1-R", arm != "V3.1-A"
    if amp and not calibration["amplitude_accepted"]:
        raise ValueError("Amplitude calibration requires review")
    if coordinate and calibration["radiometric_risk"] and not allow_risk:
        raise ValueError("Coordinated intensity gradient ratio is outside [0.6, 1.5]; review P0 and use --allow-radiometry-risk if approved")
    return calibration["lambda_a"] if amp else 0., coordinate


def require_smoke(arm, calibration_sha, protocol):
    for directory in ("smoke", f"smoke_{arm}"):
        path = OUTPUT / directory / "run_metadata.json"
        if not path.exists():
            continue
        result = read_json(path)
        record = result["arms"].get(arm)
        if (result["calibration_sha256"] == calibration_sha and result["protocol"] == protocol and
                record and record["metrics"]["updates"] == 10):
            return
    raise ValueError(f"A matching 10-update CUDA Smoke is required for {arm}")


def run_updates(model, optimizer, pairs, config, run, device, smoke):
    original, relation = DirectFusionLosses().to(device), MCRLV31Loss().to(device)
    groups = optimizer.param_groups
    params = tuple(p for g in groups for p in g["params"])
    core = tuple(p for g in groups if g["group_name"] in v1.CORE for p in g["params"])
    initial = v1.vectors(core)
    initial_norm = float(initial.norm())
    accum = config["accumulation_steps"]
    limit, offset = (10 if smoke else 1000), (run["epoch"] - 1) * 1000
    total = np.zeros(len(TRAIN_FIELDS))
    window = None
    n, pixels = 0, 0
    ids, rows, probe = [], [], []
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats(device)
    for index, batch in enumerate(v1.loader(pairs, config), 1):
        if (index - 1) % accum == 0:
            update_ids, gradients = [], {}
        ids.extend(batch[3])
        update_ids.extend(batch[3])
        i, g, losses, rates, f = forward(model, batch, device, original, relation, amplitude=bool(run["lambda_a"]),
                                         coordinate=run["coordinate"], stats=True)
        objective = training_objective(i, g, losses, run["lambda_r"], run["lambda_a"], run["coordinate"])
        values = (objective, i, g, *losses.values())
        batch_stats = v2.logs_for_update(f, values, rates).cpu().numpy()
        if not np.isfinite(batch_stats).all():
            raise FloatingPointError(f"Non-finite V3.1 loss or output: {list(batch[3])}")
        total += batch_stats[:len(TRAIN_FIELDS)]
        window = batch_stats.astype(np.float64) if window is None else window + batch_stats
        pixels += f.numel()
        n += 1
        if smoke:
            for key, enabled in (("L_A", run["lambda_a"]), ("L_I_coord", run["coordinate"]), ("L_sat", True)):
                if enabled:
                    grad = v1.vectors(torch.autograd.grad(losses[key], core, retain_graph=True)) / accum
                    gradients[key] = gradients.get(key, 0) + grad
        (objective / accum).backward()
        if index % accum:
            continue
        update = index // accum
        try:
            preclip = float(torch.nn.utils.clip_grad_norm_(params, config["clip_grad"], error_if_nonfinite=True))
        except RuntimeError as error:
            raise FloatingPointError(f"Invalid gradient at update {update}: {update_ids}") from error
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if smoke:
            norms = {key: float(grad.norm()) for key, grad in gradients.items()}
            if not all(math.isfinite(n) for n in norms.values()) or not all(bool(p.isfinite().all()) for p in params):
                raise FloatingPointError(f"Smoke found non-finite gradients or parameters: {update_ids}")
            if window[-1] / pixels >= .95:
                raise ValueError(f"Smoke output nearly saturated: {update_ids}")
            probe.append(dict(update=update, scene_ids=update_ids, gradient_norms=norms))
        if smoke or update % 100 == 0:
            row = dict(update=offset + update, **dict(zip((*TRAIN_FIELDS, *rates), window[:-3] / n)),
                       preclip_norm=preclip, core_relative_change=float((v1.vectors(core) - initial).norm()) / initial_norm,
                       **v1.radiometry(*window[-3:], pixels),
                       peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20)
            if not np.isfinite(list(row.values())).all():
                raise FloatingPointError(f"Invalid training statistics: {update_ids}")
            rows.append(row)
            window, n, pixels = None, 0, 0
            print(f"{run['arm']} update {offset + update}/{offset + limit}", flush=True)
    if ids != [pair[0].stem for pair in pairs] or len(ids) != limit * accum * config["batch_size"] or (
        {int(state["step"].item()) for state in optimizer.state.values()} != {offset + limit}):
        raise ValueError("Incomplete V3.1 training budget or scene order")
    if not all(bool(p.isfinite().all()) for p in params):
        raise FloatingPointError("Non-finite final model")
    if smoke and any(not any(row["gradient_norms"][key] > 0 for row in probe) for key in probe[0]["gradient_norms"]):
        raise ValueError("No finite nonzero gradient for an enabled Smoke objective")
    return (dict(zip(TRAIN_FIELDS, (total / (limit * accum)).tolist()), samples=len(ids), updates=limit,
                 cumulative_updates=offset + limit), rows, probe, ids)


def register_epoch(record):
    run = record["protocol"]
    folder = Path(record["checkpoint"]).parent
    metadata = (folder / "run_metadata.json").as_posix()
    config = run["base"]["matched_training"]
    identifier = f"{GROUP}-TRAIN-E{record['epoch']:03d}-{record['arm']}"
    register_many_safely([dict(id=identifier, comparable_group=identifier, dataset="QXS-SAROPT", method=record["arm"],
        split="train", offset=0, sample_count=record["metrics"]["samples"], task="training", status="training_complete",
        result_dir=folder.as_posix(), metadata_path=metadata, checkpoint=record["checkpoint"],
        checkpoint_sha256=record["checkpoint_sha256"], parent_checkpoint=run["start_checkpoint"]["checkpoint"],
        parent_checkpoint_sha256=run["start_checkpoint"]["checkpoint_sha256"], split_manifest=config["split_manifest"],
        split_manifest_sha256=config["split_manifest_sha256"], metric_profile="training_loss", output_policy="float_loss",
        metrics=record["metrics"], metric_source=dict(type="json_paths", path=metadata,
            paths={key: ["metrics", key] for key in record["metrics"]}))])


def train_arm(state, config, pairs, device, protocol, arm, epoch, *, allow_risk, smoke=False):
    selected, p0_sha = p0_selection()
    if arm not in selected:
        raise ValueError(f"P0 did not select {arm}; eligible arms: {selected}")
    calibration = load_calibration(protocol)
    if p0_sha != calibration["p0_screening_sha256"]:
        raise ValueError("Calibration no longer matches P0 decision")
    weight, coordinate = arm_weights(arm, calibration, allow_risk)
    folder = epoch_folder(arm, epoch)
    previous = epoch_record(arm, 1) if epoch == 2 else None
    evidence = {}
    if previous:
        import e2_mcrl_v31_evaluation as evaluation
        evidence = evaluation.screening_evidence(arm, 1, previous, "eligible_for_resume")
    parents = {key: previous[key] for key in ("checkpoint", "checkpoint_sha256")} if previous else dict(
        checkpoint=config["parent_checkpoint"], checkpoint_sha256=config["parent_checkpoint_sha256"])
    ordered = v1.training_order(pairs, epoch, config)
    run = dict(base=protocol, arm=arm, epoch=epoch, seed=41 + epoch, lambda_a=weight, lambda_r=v2.REL_WEIGHT,
               coordinate=coordinate, gradient_weight=10., start_checkpoint=parents, p0_screening_sha256=p0_sha,
               calibration_sha256=sha256_file(CALIBRATION), resume_evidence=evidence,
               train_order_sha256=hashlib.sha256("\n".join(pair[0].stem for pair in ordered).encode()).hexdigest(),
               radiometric_risk_acknowledged=bool(coordinate and calibration["radiometric_risk"] and allow_risk))
    if not smoke and folder.exists():
        record = epoch_record(arm, epoch)
        if record["protocol"] != run:
            raise FileExistsError(f"Training output differs from current protocol: {folder}")
        register_epoch(record)
        return
    if not smoke and epoch == 1:
        require_smoke(arm, run["calibration_sha256"], protocol)
    v1.matched.trainer.set_seed(42)
    model, groups = v1.matched.make_training_model(state, device)
    model.train()
    optimizer = torch.optim.AdamW(groups, weight_decay=config["weight_decay"], betas=v1.BETAS)
    if previous:
        saved = torch.load(parents["checkpoint"], map_location="cpu", weights_only=True)
        if saved["protocol"] != previous["protocol"] or any(previous["protocol"][key] != run[key] for key in
                ("base", "lambda_a", "lambda_r", "coordinate", "calibration_sha256", "p0_screening_sha256")):
            raise ValueError("Resume attempted with a different V3.1 objective or calibration")
        if [g["group_name"] for g in groups] != [g["group_name"] for g in saved["optimizer"]["param_groups"]]:
            raise ValueError("AdamW groups changed")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        v1.restore_rng(saved["rng"], device)
        random.seed(run["seed"])
    metrics, rows, probe, ids = run_updates(model, optimizer, ordered[:80] if smoke else ordered,
                                            config, run, device, smoke)
    if smoke:
        return dict(protocol=run, metrics=metrics, updates=rows, diagnostics=probe)
    work = v1.pending(folder)
    checkpoint = work / f"epoch_{epoch:03d}.pth"
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), rng=v1.rng_state(device),
                    variant="lwpd_e2", arm=arm, epoch=epoch, args=dict(variant="lwpd_e2"), protocol=run), checkpoint)
    record = dict(arm=arm, epoch=epoch, protocol=run, protocol_sha256=v1.digest(run), git_head=v1.code_version(),
                  checkpoint=(folder / checkpoint.name).as_posix(), checkpoint_sha256=sha256_file(checkpoint),
                  metrics=metrics, sample_ids=ids)
    write_csv(work / "updates.csv", tuple(rows[0]), (row.values() for row in rows))
    write_json(work / "run_metadata.json", record)
    work.rename(folder)
    register_epoch(record)


def smoke(state, config, pairs, device, protocol, selected, allow_risk):
    calibration = load_calibration(protocol)
    for arm in selected:
        arm_weights(arm, calibration, allow_risk)
    root = OUTPUT / ("smoke" if selected == p0_selection()[0] else "smoke_" + selected[0])
    bound = dict(protocol=protocol, protocol_sha256=v1.digest(protocol), selected=selected,
                 calibration_sha256=sha256_file(CALIBRATION),
                 risk_acknowledged=calibration["radiometric_risk"] and allow_risk)
    if root.exists():
        saved = read_json(root / "run_metadata.json")
        if any(saved[key] != value for key, value in bound.items()):
            raise FileExistsError(f"Smoke archive uses a different protocol: {root}")
        return
    work = v1.pending(root)
    results = {}
    try:
        for arm in selected:
            results[arm] = train_arm(state, config, pairs, device, protocol, arm, 1, allow_risk=allow_risk, smoke=True)
    except Exception as error:
        write_json(work / "failure.json", dict(error=str(error), completed=results))
        raise
    write_json(work / "run_metadata.json", dict(bound, git_head=v1.code_version(), arms=results))
    work.rename(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("p0", "diagnose", "probe", "calibrate", "smoke", "train", "val200",
                                          "pilot", "resume", "val800", "val1000"))
    parser.add_argument("--arm", choices=(*ARMS, "all"), default="all")
    parser.add_argument("--epoch", choices=(1, 2), type=int)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--allow-radiometry-risk", action="store_true")
    args = parser.parse_args()
    if args.stage in ("p0", "diagnose", "probe", "calibrate", "pilot") and (args.arm != "all" or args.epoch is not None):
        parser.error("This stage uses the complete frozen P0 selection")
    if args.stage in ("train", "smoke") and args.epoch not in (None, 1):
        parser.error("Use resume for the second round")
    if args.stage == "resume" and (args.arm == "all" or args.epoch not in (None, 2)):
        parser.error("Select one candidate for epoch-2 continuation")
    device = v1.cuda_device(args.device)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 support is required")
    state, config, pairs, _ = v1.matched.inputs(device)
    v1.verify_protocol(state, config)
    protocol = training_protocol(config)
    import e2_mcrl_v31_evaluation as evaluation

    paths = None
    if args.stage in ("p0", "diagnose", "probe", "pilot", "val200", "val800", "val1000"):
        paths = evaluation.historical_paths(config, archived_controls(config))
    if args.stage in ("p0", "diagnose", "probe", "pilot"):
        diagnostics.p0(config, paths, device, diagnostics=args.stage != "probe", probe=args.stage != "diagnose")
        if args.stage != "pilot":
            return
        if not p0_selection()[0]:
            print("P0 did not select a training arm; pilot stopped.", flush=True)
            return
    if args.stage in ("calibrate", "pilot"):
        calibrate(state, config, pairs, device, protocol)
        if args.stage == "calibrate":
            return
    selected = p0_selection()[0]
    if args.arm != "all":
        if args.arm not in selected:
            parser.error(f"P0 did not select {args.arm}")
        selected = [args.arm]
    if not selected:
        parser.error("P0 did not select any training arm")
    selector = args.arm
    if args.stage == "pilot":
        calibration = load_calibration(protocol)
        eligible = []
        for arm in selected:
            try:
                arm_weights(arm, calibration, args.allow_radiometry_risk)
            except ValueError as error:
                print(f"{arm} paused: {error}", flush=True)
            else:
                eligible.append(arm)
        if not eligible:
            print("No P0-selected arm passed calibration; pilot stopped.", flush=True)
            return
        if eligible != selected:
            selected, selector = eligible, eligible[0]
    if args.stage in ("smoke", "pilot"):
        smoke(state, config, pairs, device, protocol, selected, args.allow_radiometry_risk)
    if args.stage in ("train", "resume", "pilot"):
        for arm in selected:
            train_arm(state, config, pairs, device, protocol, arm, 2 if args.stage == "resume" else 1,
                      allow_risk=args.allow_radiometry_risk)
    if args.stage in ("val200", "val800", "val1000", "pilot"):
        stage = "val200" if args.stage == "pilot" else args.stage
        evaluation.validate(stage, selector, selected, args.epoch or 1, config, paths, device, protocol)


if __name__ == "__main__":
    main()
