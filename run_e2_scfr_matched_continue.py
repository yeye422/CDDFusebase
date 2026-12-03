"""Continue SCFR-J and V2-H through matched rounds 2-4, with fixed val200 after each round."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch

import e2_drpr_evaluation as reference
import run_e2_mcrl_pilot as v1
import run_e2_scfr_pilot as scfr
import run_e2_scfr_readout_probe as p0
from diagnose_e2_v2h_supervision import ARCHIVE, POLICY, begin_run, use_fp32
from e2_scfr_evaluation import PAIR_FIELDS, metric_series, pair_table, read_reference, score
from run_dcfd_frozen import device_identity, quantize, source_pair
from run_e2_aspr_pilot import summarize, write_csv
from run_e2_drpr_pilot import register_many_safely
from run_e2_mcrl_v2_pilot import REL_WEIGHT
from run_qxs_reference_test1000 import read_json, write_json
from train_direct_fusion import sha256_file
from utils.dataset_os import digest_splits
from utils.fusion_metrics import DEFAULT_PROFILE


PARENTS = {"V2-H-Continue": "V2-H", "SCFR-J-Continue": "SCFR-J"}
V2, J = tuple(PARENTS)
FIELDS = (*p0.LOSS_FIELDS, "recovery_O", "recovery_S", "optimized_total")
SOURCES = (Path(__file__).name, *scfr.SOURCES, *p0.SOURCES)


def initial_records():
    v2 = read_json(ARCHIVE)["checkpoints"]["V2-H"]
    j = read_json(p0.ARCHIVED / "run_metadata.json")["checkpoints"]["SCFR-J"]
    return {V2: v2, J: j}


def load_checkpoint(record):
    path = Path(record["checkpoint"])
    if sha256_file(path) != record["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint checksum mismatch: {path}")
    return torch.load(path, map_location="cpu", weights_only=True)


def setup(arm, state, config, device):
    v1.matched.trainer.set_seed(config["seed"])
    if arm == J:
        model, recovery, groups = scfr.init_model(state, device, config["seed"])
        groups.append(dict(params=tuple(recovery.parameters()), lr=scfr.NEW_LR, group_name="recovery"))
    else:
        model, groups = v1.matched.make_training_model(state, device)
        recovery = None
    return model.train(), recovery, torch.optim.AdamW(groups, betas=v1.BETAS, weight_decay=config["weight_decay"])


def initialize(arm, model, recovery, optimizer, previous, record, epoch, reset, device):
    model.load_state_dict(previous["model"], strict=True)
    if arm == J:
        if epoch == 2:
            path = Path(record["checkpoint"]).parent / "recovery.pth"
            if sha256_file(path) != record["recovery_sha256"]:
                raise ValueError("SCFR-J recovery checkpoint changed")
            heads = torch.load(path, map_location="cpu", weights_only=True)
        else:
            heads = previous["recovery"]
        recovery.load_state_dict(heads, strict=True)
    if not reset:
        saved = previous["optimizer"]
        if [group["group_name"] for group in saved["param_groups"]] != [group["group_name"] for group in optimizer.param_groups]:
            raise ValueError(f"Optimizer groups differ for {arm}")
        optimizer.load_state_dict(saved)
        v1.restore_rng(previous["rng"], device)


def compute(objectives, model, recovery, inputs, weights):
    if recovery is not None:
        out, intensity, gradient, relation, source, _ = objectives(model, recovery, inputs)
    else:
        optical, sar, valid = inputs
        with torch.autocast(optical.device.type, dtype=torch.bfloat16):
            fused = model(optical, sar)
        base, intensity, gradient = objectives.original.fusion(optical, sar, fused, valid, 10.)
        relation = objectives.relation(fused, optical, sar, valid, direct_grad=False)[0]["L_sat"]
        out = base + REL_WEIGHT * relation
        source = (out.new_zeros(()), out.new_zeros(()))
    total = out + sum(w * value for w, value in zip(weights, source)) if recovery is not None else out
    return intensity, 10. * gradient, REL_WEIGHT * relation, out, *source, total


def epoch_steps(arm, model, recovery, optimizer, pairs, config, weights, epoch, device):
    objectives = scfr.Objectives(device)
    accum = config["accumulation_steps"]
    parameters = tuple(p for group in optimizer.param_groups for p in group["params"])
    initial_steps = {int(row["step"].item()) for row in optimizer.state.values()}
    if len(initial_steps) > 1:
        raise ValueError(f"Inconsistent optimizer steps: {arm}")
    initial_step = next(iter(initial_steps), 0)
    totals = np.zeros(len(FIELDS))
    seen, rows = [], []
    optimizer.zero_grad(set_to_none=True)
    random.seed(config["seed"] + epoch - 1)
    for batch_index, batch in enumerate(v1.loader(pairs, config), 1):
        if (batch_index - 1) % accum == 0:
            window = torch.zeros(len(FIELDS), device=device)
        seen.extend(batch[3])
        values = compute(objectives, model, recovery, scfr.batch_on_device(batch, device), weights)
        window += torch.stack(values).detach() / accum
        (values[-1] / accum).backward()
        if batch_index % accum:
            continue
        update = batch_index // accum
        values = window.tolist()
        if not np.isfinite(values).all():
            raise FloatingPointError(f"Non-finite loss in {arm} epoch {epoch} update {update}")
        norm = torch.nn.utils.clip_grad_norm_(parameters, config["clip_grad"], error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        totals += values
        if update == 1 or update % 100 == 0:
            rows.append((update, (epoch - 1) * config["updates"] + update, *values, norm.item()))
            print(f"{arm} epoch {epoch} {update}/{config['updates']}", flush=True)
    if (seen != [pair[0].stem for pair in pairs] or len(seen) != config["samples"] or
            {int(row["step"].item()) for row in optimizer.state.values()} != {initial_step + config["updates"]} or
            not all(p.isfinite().all().item() for p in parameters)):
        raise ValueError(f"Incomplete or non-finite training: {arm} epoch {epoch}")
    return dict(zip(FIELDS, (totals / config["updates"]).tolist())), rows, seen, initial_step + config["updates"]


def train_arm(folder, arm, parent, previous, epoch, state, config, pairs, policy, device):
    previous_state = load_checkpoint(previous)
    reset = epoch == 2 and policy == "matched_adamw_restart"
    model, recovery, optimizer = setup(arm, state, config, device)
    initialize(arm, model, recovery, optimizer, previous_state, parent, epoch, reset, device)
    if reset:
        v1.matched.trainer.set_seed(config["seed"] + epoch - 1)
    del previous_state
    weights = tuple(parent["auxiliary_weights"]) if arm == J else (0., 0.)
    work = begin_run(folder)
    metrics, rows, ids, step = epoch_steps(arm, model, recovery, optimizer, pairs, config, weights, epoch, device)
    split = dict(train=ids, val=[], test=[])
    write_json(work / "split_manifest.json", dict(parent_manifest=config["split_manifest"],
               parent_manifest_sha256=config["split_manifest_sha256"], splits=split, splits_sha256=digest_splits(split)))
    checkpoint = work / f"epoch_{epoch:03d}.pth"
    torch.save(dict(model=model.state_dict(), recovery=None if recovery is None else recovery.state_dict(),
                    optimizer=optimizer.state_dict(), rng=v1.rng_state(device), arm=arm, epoch=epoch, policy=policy), checkpoint)
    protocol = dict(continuation_policy=policy, epoch=epoch, arm=arm, lambda_r=REL_WEIGHT, lambda_aux=weights,
        previous_checkpoint=previous["checkpoint"], previous_checkpoint_sha256=previous["checkpoint_sha256"],
        round1_checkpoint=parent["checkpoint"], round1_checkpoint_sha256=parent["checkpoint_sha256"],
        train_order_sha256=digest_splits(split), seed=config["seed"] + epoch - 1, clip_grad=config["clip_grad"],
        weight_decay=config["weight_decay"], adamw_betas=v1.BETAS,
        learning_rates={group["group_name"]: group["lr"] for group in optimizer.param_groups},
        precision="bf16_forward_fp32_loss", device=device_identity(device),
        sources={name: sha256_file(Path(name)) for name in dict.fromkeys(SOURCES)})
    write_csv(work / "updates.csv", ("update", "cumulative_update", *FIELDS, "preclip_norm"), rows)
    write_json(work / "run_metadata.json", dict(protocol, checkpoint=(folder / checkpoint.name).as_posix(),
               checkpoint_sha256=sha256_file(checkpoint), samples=len(ids), updates=config["updates"],
               optimizer_step=step, cumulative_updates=epoch * config["updates"], metrics=metrics,
               split_manifest=(folder / "split_manifest.json").as_posix(),
               split_manifest_sha256=sha256_file(work / "split_manifest.json")))
    work.rename(folder)


def from_record(folder, epoch, arm, policy, previous):
    rec = read_json(folder / "run_metadata.json")
    if ((rec["epoch"], rec["arm"], rec["continuation_policy"], rec["previous_checkpoint_sha256"]) !=
            (epoch, arm, policy, previous["checkpoint_sha256"]) or
            rec["checkpoint_sha256"] != sha256_file(Path(rec["checkpoint"])) or
            rec["split_manifest_sha256"] != sha256_file(Path(rec["split_manifest"]))):
        raise ValueError(f"Existing continuation does not match its protocol: {folder}")
    return rec


def register_training(folder, rec):
    metadata = (folder / "run_metadata.json").as_posix()
    identifier = f"QXS-SCFR-MATCHED-{rec['continuation_policy']}-E{rec['epoch']}-{rec['arm']}"
    register_many_safely([dict(id=identifier, comparable_group=identifier, method=rec["arm"], dataset="QXS-SAROPT",
        task="training", status="training_complete", split="train", offset=0, sample_count=rec["samples"],
        result_dir=folder.as_posix(), metadata_path=metadata, checkpoint=rec["checkpoint"], checkpoint_sha256=rec["checkpoint_sha256"],
        parent_checkpoint=rec["previous_checkpoint"], parent_checkpoint_sha256=rec["previous_checkpoint_sha256"],
        split_manifest=rec["split_manifest"], split_manifest_sha256=rec["split_manifest_sha256"], metric_profile="training_loss",
        output_policy="float_loss", metrics=rec["metrics"],
        metric_source=dict(type="json_paths", path=metadata, paths={key: ["metrics", key] for key in rec["metrics"]}))])


@torch.inference_mode()
def evaluate(work, epoch, policy, records, parents, device):
    cached, _, pool, manifest, j_scores, _, archive_files = p0.load_reference()
    ids = list(pool)
    if cached["checkpoint_sha256"] != parents[J]["checkpoint_sha256"]:
        raise ValueError("SCFR-J reference and continuation parent differ")
    results = {"V2-H": read_reference("V2-H", ids), "SCFR-J": [j_scores[scene] for scene in ids]}
    for arm, rec in records.items():
        model = scfr.SCFR() if arm == J else v1.matched.trainer.DirectFusionCDDFuse("lwpd_e2")
        saved = load_checkpoint(rec)
        if (saved["arm"], saved["epoch"], saved["policy"]) != (arm, epoch, policy):
            raise ValueError(f"Unexpected round state: {arm}")
        model.load_state_dict(saved["model"], strict=True)
        del saved
        model.to(device).eval().requires_grad_(False)
        results[arm] = []
        for index, scene in enumerate(ids, 1):
            _, sar, ycc, inputs = source_pair(pool[scene], device)
            fused = quantize(model(*inputs))
            results[arm].append(score(fused, ycc[:, :, 0], sar))
            if index == 1 or index % 25 == 0:
                print(f"epoch {epoch} {arm} val200 {index}/{len(ids)}", flush=True)
        del model
    for arm in results:
        (work / arm).mkdir()
    contrasts = [(V2, J), ("SCFR-J", J), ("V2-H", V2)]
    summary = summarize(work, ids, results, contrasts, diagnostic_fields=(), source_metrics=PAIR_FIELDS)
    series = metric_series(results)
    comparisons = pair_table(series, contrasts)
    e2 = read_reference(reference.E2, ids)
    ms_index = reference.METRICS.index("MS_SSIM")
    series["MS_SSIM"][reference.E2] = np.asarray([row[0][ms_index] for row in e2], dtype=float)
    coverage = {}
    for left, right in contrasts:
        coverage[f"{left}_vs_{right}"] = reference.ms_screen_comparison(series["MS_SSIM"], ids, left, right)
        comparisons[(left, right)]["MS_SSIM"] = coverage[f"{left}_vs_{right}"]["stats"]
    write_json(work / "registry_metrics.json", summary)
    write_json(work / "matched_pairs.json", {f"{a}_vs_{b}": values for (a, b), values in comparisons.items()})
    write_json(work / "fixed_e2_ms_ssim_coverage.json", coverage)
    write_json(work / "run_metadata.json", dict(epoch=epoch, continuation_policy=policy, scene_ids=ids,
        split_manifest=manifest.as_posix(), split_manifest_sha256=sha256_file(manifest), metric_profile=DEFAULT_PROFILE,
        output_policy=POLICY, inference_precision="fp32", device=device_identity(device),
        checkpoints={**{name: parents[arm] for arm, name in PARENTS.items()}, **records},
        archive_sha256={path.as_posix(): sha256_file(path) for path in (*archive_files, ARCHIVE)}))


def register_evaluation(output, policy, epoch):
    metadata = output / "run_metadata.json"
    record = read_json(metadata)
    source = output / "registry_metrics.json"
    group = f"QXS-SCFR-MATCHED-{policy}-E{epoch}-VAL200"
    entries = []
    for arm, metrics in read_json(source).items():
        folder = output / arm
        saved = record["checkpoints"][arm]
        entries.append(dict(id=f"{group}-{arm}", comparable_group=group, method=arm, dataset="QXS-SAROPT", task="validation",
            status="validation_complete", split="val", offset=0, sample_count=len(record["scene_ids"]),
            selected_scene_ids=record["scene_ids"], result_dir=folder.as_posix(), metadata_path=metadata.as_posix(),
            raw_metrics=(folder / "metrics.csv").as_posix(), checkpoint=saved["checkpoint"], checkpoint_sha256=saved["checkpoint_sha256"],
            split_manifest=record["split_manifest"], split_manifest_sha256=record["split_manifest_sha256"],
            metric_profile=DEFAULT_PROFILE, output_policy=POLICY, metrics=metrics,
            metric_source=dict(type="json_paths", path=source.as_posix(), paths={key: [arm, key] for key in metrics})))
    register_many_safely(entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--through", type=int, choices=(2, 3, 4), default=4)
    parser.add_argument("--restart-adamw", action="store_true", help="Reset both optimizers only at the start of round 2")
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("CUDA BF16 is required for matched continuation")
    device = torch.device(args.device)
    use_fp32()
    parents = initial_records()
    if not args.restart_adamw and any(not {"optimizer", "rng"} <= load_checkpoint(rec).keys() for rec in parents.values()):
        parser.error("Exact continuation requires both optimizer and RNG states. SCFR-J lacks them; use --restart-adamw for a matched reset.")
    policy = "matched_adamw_restart" if args.restart_adamw else "exact_resume"
    state, config, first = scfr.matched_inputs(device)
    archived_config = parents[J]["matched_training"]
    if any(archived_config[key] != config[key] for key in ("train_order_sha256", "split_manifest_sha256", "dataset_config",
            "batch_size", "accumulation_steps", "clip_grad", "weight_decay", "learning_rates", "precision")):
        raise ValueError("Current training settings differ from the archived SCFR-J protocol")
    previous = parents.copy()
    for epoch in range(2, args.through + 1):
        name = f"epoch_{epoch:03d}"
        root = Path("models/e2_scfr_matched_continue_v1") / policy / name
        pairs = v1.training_order(first, epoch, config)
        records = {}
        for arm, parent in parents.items():
            folder = root / arm
            if not folder.exists():
                train_arm(folder, arm, parent, previous[arm], epoch, state, config, pairs, policy, device)
            records[arm] = from_record(folder, epoch, arm, policy, previous[arm])
            register_training(folder, records[arm])
        output = Path("test_result/e2_scfr_matched_continue_v1") / policy / name / "val200"
        if output.exists():
            meta = read_json(output / "run_metadata.json")
            if (meta["epoch"], meta["continuation_policy"]) != (epoch, policy) or any(
                    meta["checkpoints"][arm]["checkpoint_sha256"] != row["checkpoint_sha256"] for arm, row in records.items()):
                raise ValueError(f"Existing validation belongs to another round: {output}")
        else:
            work = begin_run(output)
            evaluate(work, epoch, policy, records, parents, device)
            work.rename(output)
        register_evaluation(output, policy, epoch)
        previous = records


if __name__ == "__main__":
    main()
