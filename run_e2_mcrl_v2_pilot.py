"""Run the matched MCRL-V2 pilot on the original QXS LWPD-E2."""

import argparse
import hashlib
import math
import random
from pathlib import Path
from statistics import median
from uuid import uuid4

import numpy as np
import torch

import run_e2_mcrl_pilot as v1
from e2_mcrl_v2_loss import ETA_DIRECT, LOSS_FIELDS, MARGIN_RHO, MCRLV2Loss, combined_loss
from run_e2_aspr_pilot import write_csv
from run_e2_drpr_pilot import archived_controls, register_many_safely
from run_qxs_reference_test1000 import read_json, write_json
from train_direct_fusion import DirectFusionLosses, sha256_file

ARMS = ("V2-H", "V2-HD")
MODEL_ROOT = Path("models/e2_mcrl_v2/seed42")
OUTPUT = Path("test_result/e2_mcrl_v2")
CALIBRATION = MODEL_ROOT / "calibration.json"
GROUP = "QXS-E2-MCRL-V2-SEED42"
REL_WEIGHT = .20870825796016754
OBJECTIVES = ("I", "G", "rel", "sat", "direct")
TRAIN_FIELDS = ("L_total", "L_I", "L_G", *LOSS_FIELDS)


def protocol_for(config):
    inherited = v1.load_calibration(v1.provenance(config))
    if inherited != REL_WEIGHT:
        raise ValueError("Unexpected frozen V1 relation weight")
    return dict(matched_training=config, gradient_weight=10., lambda_r=inherited, margin_rho=MARGIN_RHO, eta_direct=ETA_DIRECT,
                direct_target_ratio=.5, v1_calibration_sha256=sha256_file(v1.CALIBRATION),
                v1_calibration=v1.CALIBRATION.as_posix(), augmentation=v1.AUGMENT,
                continuation_seed="42 + epoch - 1", adamw_betas=list(v1.BETAS),
                source_sha256={name: sha256_file(Path(name)) for name in (
                    "e2_mcrl_loss.py", "run_e2_mcrl_pilot.py", "e2_mcrl_v2_loss.py", "run_e2_mcrl_v2_pilot.py")})


def forward_batch(model, batch, device, original, relation, *, direct_grad, v1_grad=False, diagnostics=False):
    optical, sar, valid = (image.to(device, non_blocking=True) for image in batch[:3])
    with torch.autocast(device.type, dtype=torch.bfloat16):
        fused = model(optical, sar)
    base, intensity, gradient = original.fusion(optical, sar, fused, valid, 10.)
    losses, rates = relation(fused, optical, sar, valid, direct_grad=direct_grad,
                            v1_grad=v1_grad, diagnostics=diagnostics)
    return base, intensity, gradient, losses, rates, fused, valid


def norm_and_cos(vectors):
    norms = {name: float(value.norm()) for name, value in vectors.items()}
    cosines = {}
    for a, b in (("sat", "direct"), ("direct", "I"), ("direct", "G")):
        denominator = norms[a] * norms[b]
        cosines[f"cos_{a}_{b}"] = float(vectors[a].dot(vectors[b])) / denominator if denominator else None
    return norms, cosines


def calibration_batches(state, config, pairs, device):
    expected = read_json(v1.CALIBRATION)["batches"]
    v1.matched.trainer.set_seed(v1.matched.SEED)
    model, groups = v1.matched.make_training_model(state, device)
    model.train()
    groups = {group["group_name"]: group["params"] for group in groups}
    parameters = tuple(p for name in v1.CORE for p in groups[name])
    sizes = [sum(p.numel() for p in groups[name]) for name in v1.CORE]
    original, relation = DirectFusionLosses().to(device), MCRLV2Loss().to(device)
    accum = config["accumulation_steps"]
    for index, batch in enumerate(v1.loader(pairs[:32], config)):
        if index % accum == 0:
            grads = {name: None for name in OBJECTIVES}
            output_grads = {name: [] for name in OBJECTIVES}
            ids, hashes, valid_fractions, active = [], [], [], []
        _, intensity, gradient, losses, rates, fused, valid = forward_batch(
            model, batch, device, original, relation, direct_grad=True, v1_grad=True, diagnostics=True)
        ids.extend(batch[3])
        hashes.append(hashlib.sha256(torch.stack(batch[:3]).numpy().tobytes()).hexdigest())
        valid_fractions.extend(valid.mean((1, 2, 3)).tolist())
        active.append(dict(zip(rates, v1.checked(tuple(rates.values()), batch[3]).tolist())))
        objectives = (intensity, gradient, losses["L_rel_v1"], losses["L_sat"], losses["L_direct"])
        v1.checked(objectives, batch[3])
        for name, value in zip(OBJECTIVES, objectives):
            out, *parameters_grad = torch.autograd.grad(value, (fused, *parameters), retain_graph=name != "direct")
            vector = v1.vectors(parameters_grad) / accum
            grads[name] = vector if grads[name] is None else grads[name] + vector
            output_grads[name].append(v1.vectors((out,)) / accum)
        if (index + 1) % accum == 0:
            locked = expected[index // accum]
            if ids != locked["scene_ids"] or hashes != locked["microbatch_sha256"]:
                raise ValueError(f"V2 calibration inputs differ from the frozen V1 batch: {ids}")
            locations = {"F": {name: torch.cat(chunks) for name, chunks in output_grads.items()}, "core": grads}
            for pos, module in enumerate(v1.CORE):
                locations[module] = {name: vector.split(sizes)[pos] for name, vector in grads.items()}
            statistics = {name: norm_and_cos(vectors) for name, vectors in locations.items()}
            if not all(math.isfinite(value) for norms, _ in statistics.values() for value in norms.values()):
                raise FloatingPointError(f"Non-finite calibration gradient: {ids}, hinge activation {active}")
            yield dict(scene_ids=ids, microbatch_sha256=hashes, valid_fraction=valid_fractions,
                       rates={key: float(np.mean([rate[key] for rate in active])) for key in active[0]},
                       locations=statistics)


def calibration(protocol):
    summary = read_json(OUTPUT / "calibration/summary.json")
    weight = summary["lambda_d"]
    if (summary["protocol"] != protocol or summary["protocol_sha256"] != v1.digest(protocol) or
            not summary["accepted"] or not math.isfinite(weight) or not 0 < weight <= 1000):
        raise ValueError("Direct-structure calibration requires review; see calibration/summary.json")
    if not CALIBRATION.exists():
        CALIBRATION.parent.mkdir(parents=True, exist_ok=True)
        temp = CALIBRATION.with_name(f".calibration-{uuid4().hex}.json")
        write_json(temp, summary)
        temp.rename(CALIBRATION)
    if read_json(CALIBRATION) != summary:
        raise ValueError("Frozen calibration differs from its published summary")
    return weight


def calibrate(state, config, pairs, device, protocol):
    root = OUTPUT / "calibration"
    if root.exists():
        print(f"{CALIBRATION}: lambda_d={calibration(protocol):.10g}", flush=True)
        return
    work = v1.pending(root)
    try:
        batches = list(calibration_batches(state, config, pairs, device))
    except (ValueError, FloatingPointError) as error:
        write_json(work / "failure.json", dict(error=str(error), protocol=protocol))
        raise
    if len(batches) != 4:
        raise ValueError("Expected four effective batches for V2 calibration")
    cores = [batch["locations"]["core"][0] for batch in batches]
    ratios = [norms["I"] / (norms["direct"] + 1e-12) for norms in cores]
    weight = .5 * median(ratios)
    accepted = (all(norms["direct"] >= 1e-10 for norms in cores) and math.isfinite(weight) and 0 < weight <= 1000)
    norms_rows, cos_rows = [], []
    for index, batch in enumerate(batches, 1):
        for location, (norms, cosines) in batch["locations"].items():
            norms_rows.append((index, location, *norms.values(),
                               norms["sat"] / norms["rel"] if norms["rel"] else None,
                               weight * norms["direct"] / norms["I"] if norms["I"] else None))
            cos_rows.append((index, location, *cosines.values()))
    write_csv(work / "gradient_norms.csv", ("batch", "location", *OBJECTIVES, "sat_over_rel", "weighted_direct_over_I"), norms_rows)
    write_csv(work / "gradient_alignment.csv", ("batch", "location", "cos_sat_direct", "cos_direct_I", "cos_direct_G"), cos_rows)
    write_json(work / "summary.json", dict(protocol=protocol, protocol_sha256=v1.digest(protocol), git_head=v1.code_version(),
                                          seed=v1.matched.SEED, accepted=accepted, lambda_d=weight, ratios=ratios, batches=batches))
    work.rename(root)
    print(f"{CALIBRATION}: lambda_d={calibration(protocol):.10g}", flush=True)


def epoch_folder(arm, epoch):
    root = MODEL_ROOT / arm
    return root if epoch == 1 else root / "round_002"


def epoch_record(arm, epoch):
    folder = epoch_folder(arm, epoch)
    record = read_json(folder / "run_metadata.json")
    expected = folder / f"epoch_{epoch:03d}.pth"
    if (record["arm"], record["epoch"], record["checkpoint"], record["protocol_sha256"],
        record["metrics"]["cumulative_updates"]) != (arm, epoch, expected.as_posix(), v1.digest(record["protocol"]), 1000 * epoch):
        raise ValueError(f"Invalid V2 checkpoint record: {folder}")
    v1.matched.verified_checkpoint(expected, record["checkpoint_sha256"])
    return record


def logs_for_update(output, values, rates):
    result = output.detach().float()
    return torch.cat((torch.stack(tuple(value.detach() for value in (*values, *rates.values()))),
                      torch.stack((result.sum(), result.square().sum(), ((result <= 0) | (result >= 1)).sum()))))


def train_loop(model, optimizer, pairs, config, run, device, smoke):
    original, relation = DirectFusionLosses().to(device), MCRLV2Loss().to(device)
    parameters = tuple(p for group in optimizer.param_groups for p in group["params"])
    core = tuple(p for group in optimizer.param_groups if group["group_name"] in v1.CORE for p in group["params"])
    initial = v1.vectors(core)
    initial_norm = float(initial.norm())
    accum, direct_weight = config["accumulation_steps"], run["lambda_d"]
    offset, budget = (run["epoch"] - 1) * config["updates"], 10 if smoke else config["updates"]
    all_ids, rows, diagnostics = [], [], []
    totals = np.zeros(len(TRAIN_FIELDS))
    window = None
    window_batches = pixels = 0
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats(device)
    for index, batch in enumerate(v1.loader(pairs, config), 1):
        if (index - 1) % accum == 0:
            update_ids, smoke_grads = [], {}
        all_ids.extend(batch[3])
        update_ids.extend(batch[3])
        base, intensity, gradient, losses, rates, fused, _ = forward_batch(
            model, batch, device, original, relation, direct_grad=bool(direct_weight), diagnostics=True)
        total = combined_loss(base, losses, run["lambda_r"], direct_weight)
        values = (total, intensity, gradient, *losses.values())
        batch_log = logs_for_update(fused, values, rates).cpu().numpy()
        if not np.isfinite(batch_log).all():
            raise FloatingPointError(f"Non-finite loss or output: {list(batch[3])}")
        totals += batch_log[:len(TRAIN_FIELDS)]
        window = batch_log.astype(np.float64) if window is None else window + batch_log
        window_batches += 1
        pixels += fused.numel()
        if smoke:
            keys = ("L_sat", "L_direct") if direct_weight else ("L_sat",)
            for key in keys:
                grad = v1.vectors(torch.autograd.grad(losses[key], core, retain_graph=True)) / accum
                smoke_grads[key] = smoke_grads.get(key, 0) + grad
        (total / accum).backward()
        if index % accum:
            continue
        update = index // accum
        try:
            preclip = float(torch.nn.utils.clip_grad_norm_(parameters, config["clip_grad"], error_if_nonfinite=True))
        except RuntimeError as error:
            raise FloatingPointError(f"Non-finite accumulated gradient at update {update}: {update_ids}") from error
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if smoke:
            norms = {key: float(grad.norm()) for key, grad in smoke_grads.items()}
            if not all(math.isfinite(norm) for norm in norms.values()) or not all(bool(p.isfinite().all()) for p in parameters):
                raise FloatingPointError(f"Smoke gradient or parameter is non-finite: {update_ids}")
            if window[-1] / pixels >= .95:
                raise FloatingPointError(f"Smoke output nearly saturated: {update_ids}")
            diagnostics.append(dict(update=update, scene_ids=update_ids, relation_gradient_norms=norms))
        if smoke or update % 100 == 0:
            row = dict(update=offset + update, **dict(zip((*TRAIN_FIELDS, *rates), window[:-3] / window_batches)),
                       preclip_norm=preclip, core_relative_change=float((v1.vectors(core) - initial).norm()) / initial_norm,
                       **v1.radiometry(*window[-3:], pixels),
                       peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20)
            if not np.isfinite(list(row.values())).all():
                raise FloatingPointError(f"Non-finite update statistics: {update_ids}")
            rows.append(row)
            window = None
            window_batches = pixels = 0
            print(f"{run['arm']} update {offset + update}/{offset + budget}", flush=True)
    if (all_ids != [pair[0].stem for pair in pairs] or len(all_ids) != budget * accum * config["batch_size"] or
            set(int(item["step"].item()) for item in optimizer.state.values()) != {offset + budget}):
        raise ValueError("Incomplete matched V2 training")
    if not all(bool(p.isfinite().all()) for p in parameters):
        raise FloatingPointError("Non-finite final parameters")
    if smoke and not all(any(row["relation_gradient_norms"][name] > 0 for row in diagnostics) for name in smoke_grads):
        raise ValueError(f"No active relation gradient during smoke: {diagnostics}")
    metrics = dict(zip(TRAIN_FIELDS, (totals / (budget * accum)).tolist()), samples=len(all_ids),
                   updates=budget, cumulative_updates=offset + budget)
    return metrics, rows, diagnostics, all_ids


def register_epoch(record):
    run = record["protocol"]
    folder = Path(record["checkpoint"]).parent
    metadata = (folder / "run_metadata.json").as_posix()
    identifier = f"{GROUP}-TRAIN-E{record['epoch']:03d}-{record['arm']}"
    config = run["base"]["matched_training"]
    register_many_safely([dict(id=identifier, comparable_group=identifier, dataset="QXS-SAROPT", method=record["arm"],
        split="train", offset=0, sample_count=record["metrics"]["samples"], task="training", status="training_complete",
        result_dir=folder.as_posix(), metadata_path=metadata, checkpoint=record["checkpoint"],
        checkpoint_sha256=record["checkpoint_sha256"], parent_checkpoint=run["start_checkpoint"]["checkpoint"],
        parent_checkpoint_sha256=run["start_checkpoint"]["checkpoint_sha256"],
        split_manifest=config["split_manifest"], split_manifest_sha256=config["split_manifest_sha256"],
        metric_profile="training_loss", output_policy="float_loss", metrics=record["metrics"],
        metric_source=dict(type="json_paths", path=metadata, paths={key: ["metrics", key] for key in record["metrics"]}))])


def train(state, config, first, device, protocol, arm, epoch, smoke=False):
    calibrated = calibration(protocol)
    pairs = v1.training_order(first, epoch, config)
    previous = epoch_record(arm, 1) if epoch == 2 else None
    start = ({key: previous[key] for key in ("checkpoint", "checkpoint_sha256")} if previous else
             dict(checkpoint=config["parent_checkpoint"], checkpoint_sha256=config["parent_checkpoint_sha256"]))
    seed = v1.matched.SEED + epoch - 1
    run = dict(base=protocol, arm=arm, epoch=epoch, seed=seed, gradient_weight=10., lambda_r=REL_WEIGHT,
               lambda_d=calibrated if arm == "V2-HD" else 0., calibration_sha256=sha256_file(CALIBRATION),
               start_checkpoint=start, train_order_sha256=hashlib.sha256("\n".join(p[0].stem for p in pairs).encode()).hexdigest())
    folder = epoch_folder(arm, epoch)
    if not smoke and folder.exists():
        record = epoch_record(arm, epoch)
        if record["protocol"] != run:
            raise FileExistsError(f"Training output uses a different protocol: {folder}")
        register_epoch(record)
        return
    v1.matched.trainer.set_seed(v1.matched.SEED)
    model, groups = v1.matched.make_training_model(state, device)
    model.train()
    optimizer = torch.optim.AdamW(groups, weight_decay=config["weight_decay"], betas=v1.BETAS)
    if previous:
        saved = torch.load(start["checkpoint"], map_location="cpu", weights_only=True)
        if saved["protocol"] != previous["protocol"] or any(previous["protocol"][key] != run[key]
                for key in ("base", "lambda_r", "lambda_d", "calibration_sha256")):
            raise ValueError("Continuation protocol or frozen weights changed")
        if [g["group_name"] for g in groups] != [g["group_name"] for g in saved["optimizer"]["param_groups"]]:
            raise ValueError("AdamW parameter groups changed")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        v1.restore_rng(saved["rng"], device)
        random.seed(seed)
    metrics, rows, diagnostics, ids = train_loop(model, optimizer, pairs[:80] if smoke else pairs, config, run, device, smoke)
    if smoke:
        return dict(protocol=run, metrics=metrics, updates=rows, diagnostics=diagnostics)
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


def smoke(state, config, pairs, device, protocol):
    weight = calibration(protocol)
    root = OUTPUT / "smoke"
    if root.exists():
        saved = read_json(root / "run_metadata.json")
        if saved["protocol"] != protocol or saved["calibration_sha256"] != sha256_file(CALIBRATION):
            raise FileExistsError(f"Smoke output uses a different protocol: {root}")
        return
    work = v1.pending(root)
    results = {}
    try:
        for arm in ARMS:
            results[arm] = train(state, config, pairs, device, protocol, arm, 1, smoke=True)
    except Exception as error:
        write_json(work / "failure.json", dict(arm=arm, error=str(error), completed=results))
        raise
    write_json(work / "run_metadata.json", dict(protocol=protocol, protocol_sha256=v1.digest(protocol),
               git_head=v1.code_version(), lambda_d=weight, calibration_sha256=sha256_file(CALIBRATION), arms=results))
    work.rename(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("diagnose", "calibrate", "smoke", "train", "val200", "resume", "val1000"))
    parser.add_argument("--device", default="cuda", choices=("cuda",))
    parser.add_argument("--arm", choices=(*ARMS, "all"), default="all")
    parser.add_argument("--epoch", type=int, choices=(1, 2))
    args = parser.parse_args()
    if args.stage in ("train", "resume"):
        expected = 1 if args.stage == "train" else 2
        if args.arm == "all" or args.epoch not in (None, expected):
            parser.error(f"{args.stage} requires one candidate and epoch {expected}")
    if args.stage in ("diagnose", "calibrate", "smoke") and (args.arm != "all" or args.epoch is not None):
        parser.error("This stage uses the frozen first-round protocol")
    device = v1.cuda_device(args.device)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The matched training protocol requires CUDA BF16 support")
    state, config, pairs, _ = v1.matched.inputs(device)
    v1.verify_protocol(state, config)
    protocol = protocol_for(config)
    if args.stage == "calibrate":
        calibrate(state, config, pairs, device, protocol)
    elif args.stage == "smoke":
        smoke(state, config, pairs, device, protocol)
    elif args.stage in ("train", "resume"):
        train(state, config, pairs, device, protocol, args.arm, 2 if args.stage == "resume" else 1)
    else:
        import e2_mcrl_v2_evaluation as evaluation

        controls = archived_controls(config)
        if args.stage == "diagnose":
            evaluation.diagnose(config, controls, device)
        else:
            evaluation.validate(args.stage, args.arm, args.epoch or 1, config, controls, device, protocol)


if __name__ == "__main__":
    main()
