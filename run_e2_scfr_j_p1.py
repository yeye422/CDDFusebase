"""Train two SCFR-J readouts on frozen features and compare them on fixed val200."""

import argparse
import hashlib
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

import e2_drpr_evaluation as reference
import run_e2_mcrl_pilot as v1
import run_e2_scfr_readout_probe as p0
from diagnose_e2_v2h_supervision import begin_run, device_identity, loss_values, rms, use_fp32
from e2_mcrl_v2_loss import MCRLV2Loss
from e2_scfr import SCFR
from e2_scfr_diagnostics import SIDES, logit_parts
from e2_scfr_evaluation import metric_series, pair_table
from rjrf_evaluation import paired_stats
from run_dcfd_frozen import quantize, source_pair
from run_e2_aspr_pilot import METRICS, summarize, write_csv
from run_e2_drpr_pilot import register_many_safely
from run_e2_iccr_screen import PAIR_FIELDS, score
from run_e2_mcrl_v2_pilot import REL_WEIGHT
from run_qxs_reference_test1000 import read_json, write_json
from train_direct_fusion import DirectFusionLosses, sha256_file
from utils.dataset_os import digest_splits, manifest_pairs


ARMS = ("Head-All", "Head-Side")
BASE = "SCFR-J"
TRAIN = Path("models/e2_scfr_j_p1_v1/seed42")
VALIDATION = Path("test_result/e2_scfr_j_p1_v1/val200_20261204")
P0 = Path("test_result/e2_scfr_j_p0_v1/screen_val32_20261203/run_metadata.json")
HEAD_KEYS = ("side_head", "e2.decoder.output.2.weight")
SAMPLES, UPDATES, ACCUM = 800, 100, 4
LR = {HEAD_KEYS[0]: 1e-4, HEAD_KEYS[1]: 2e-5}
STRUCTURE = dict(CC=.57209, SSIM=.53522, MS_SSIM=.59113, PSNR=13.93092)
FIDELITY = dict(MI=4.52, FMI=.73, VIF=.410, Qabf=.820, Nabf=.020, SCD=1.50)
OPTICAL = ("MI_O", "VIF_O")
LOSSES = p0.LOSS_FIELDS
SOURCES = (Path(__file__).name, *p0.SOURCES, "run_e2_mcrl_pilot.py", "utils/dataset_os.py")


def read_parent():
    historic = read_json(p0.ARCHIVED / "run_metadata.json")
    record = historic["checkpoints"][BASE]
    checkpoint = Path(record["checkpoint"])
    if sha256_file(checkpoint) != record["checkpoint_sha256"]:
        raise ValueError("SCFR-J checkpoint differs from the val200 archive")
    evidence = read_json(P0)
    if evidence["stage"] != "screen" or evidence["smoke"] or evidence["checkpoint_sha256"] != record["checkpoint_sha256"]:
        raise ValueError("P1 requires the SCFR-J checkpoint used in the formal P0 screen")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (state["architecture"], state["arm"], state["epoch"]) != (SCFR.ARCHITECTURE, BASE, 1):
        raise ValueError("Expected the first-round SCFR-J model")
    return record, state["model"]


def prepare(model, arm):
    if arm not in ARMS:
        raise ValueError(f"Unknown P1 arm: {arm}")
    model.eval().requires_grad_(False)
    params = dict(model.named_parameters())
    selected = HEAD_KEYS if arm == "Head-All" else HEAD_KEYS[:1]
    groups = [dict(params=[params[name].requires_grad_(True)], lr=LR[name]) for name in selected]
    return groups


def backbone(model, optical, sar):
    streams = model.streams(optical, sar)
    return streams + model.recomposition(streams)


def objective(original, relation, fused, optical, sar, valid):
    base, intensity, gradient = original.fusion(optical, sar, fused, valid, 10.)
    rel = REL_WEIGHT * relation(fused, optical, sar, valid, direct_grad=False)[0]["L_sat"]
    return intensity, 10. * gradient, rel, base + rel


def training_subset(record):
    config = record["matched_training"]
    manifest = Path(config["split_manifest"])
    if sha256_file(manifest) != config["split_manifest_sha256"]:
        raise ValueError("SCFR-J training manifest changed")
    splits, _ = manifest_pairs(v1.matched.DATA, manifest)
    pool = splits["train"]
    if len(pool) != 8000 or (config["batch_size"], config["accumulation_steps"]) != (2, ACCUM):
        raise ValueError("Expected original train8000 and effective batch size 8")
    indices = torch.randperm(len(pool), generator=torch.Generator().manual_seed(config["seed"])).tolist()
    ordered = [pool[i] for i in indices]
    order_hash = hashlib.sha256("\n".join(pair[0].stem for pair in ordered).encode()).hexdigest()
    if order_hash != config["train_order_sha256"]:
        raise ValueError("Reconstructed training order differs from SCFR-J's archived order")
    return ordered[:SAMPLES], manifest, config


def head_state(model):
    state = model.state_dict()
    return {key: state[key].detach().cpu().clone() for key in HEAD_KEYS}


def head_geometry(previous, current):
    optical, sar = previous[HEAD_KEYS[0]].chunk(2, dim=1)
    new_optical, new_sar = current[HEAD_KEYS[0]].chunk(2, dim=1)
    results = {}
    for side, old, new in zip(SIDES, (optical, previous[HEAD_KEYS[1]], sar),
                              (new_optical, current[HEAD_KEYS[1]], new_sar)):
        old, new = old.flatten().double(), new.flatten().double()
        scale = old.dot(new) / old.square().sum()
        residual = (new - scale * old).norm() / old.norm()
        results[side] = dict(scale=scale.item(), orthogonal_change_from_initial=residual.item(),
                             relative_change=((new - old).norm() / old.norm()).item())
    return results


def write_training(work, output, record, state, device):
    pairs, manifest, config = training_subset(record)
    split = dict(train=[pair[0].stem for pair in pairs], val=[], test=[])
    split_file = work / "split_manifest.json"
    write_json(split_file, dict(parent_manifest=manifest.as_posix(), parent_manifest_sha256=sha256_file(manifest),
                                selection="prefix_of_original_scfr_j_training_order",
                                parent_train_order_sha256=config["train_order_sha256"],
                                splits=split, splits_sha256=digest_splits(split)))
    v1.matched.trainer.set_seed(config["seed"])
    seed_model = SCFR().to(device).eval().requires_grad_(False)
    seed_model.load_state_dict(state, strict=True)
    initial = head_state(seed_model)
    models = {arm: deepcopy(seed_model) for arm in ARMS}
    originals, relation = DirectFusionLosses().to(device), MCRLV2Loss().to(device)
    groups = {arm: prepare(model, arm) for arm, model in models.items()}
    optimizers = {arm: torch.optim.AdamW(value, betas=v1.BETAS, weight_decay=config["weight_decay"])
                  for arm, value in groups.items()}
    traces = {arm: [] for arm in ARMS}
    seen = []
    v1.matched.trainer.set_seed(config["seed"])
    for batch_index, batch in enumerate(v1.loader(pairs, config), 1):
        seen.extend(batch[3])
        optical, sar, valid = (image.to(device, non_blocking=True) for image in batch[:3])
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
            features = backbone(seed_model, optical, sar)
            normal = seed_model.head(features).sigmoid()
        if (batch_index - 1) % ACCUM == 0:
            window = {arm: torch.zeros(len(LOSSES) + 1, device=device) for arm in ARMS}
        for arm, model in models.items():
            with torch.autocast(device.type, dtype=torch.bfloat16):
                fused = model.head(features).sigmoid()
            values = objective(originals, relation, fused, optical, sar, valid)
            (values[-1] / ACCUM).backward()
            difference = (fused.detach().float() - normal.float()).square().mean()
            window[arm] += torch.stack((*[value.detach() for value in values], difference)) / ACCUM
        if batch_index % ACCUM:
            continue
        update = batch_index // ACCUM
        for arm, optimizer in optimizers.items():
            parameters = [p for group in groups[arm] for p in group["params"]]
            norm = torch.nn.utils.clip_grad_norm_(parameters, config["clip_grad"], error_if_nonfinite=True).item()
            values = window[arm].tolist()
            if not np.isfinite(values).all():
                raise FloatingPointError(f"Non-finite P1 loss: {arm} update {update}")
            traces[arm].append((update, *values[:-1], values[-1] ** .5, norm))
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        if update == 1 or update % 10 == 0:
            print(f"P1 update {update}/{UPDATES}", flush=True)
    if seen != split["train"] or any(len(rows) != UPDATES for rows in traces.values()):
        raise ValueError("P1 training did not complete the fixed sample and update budget")
    for arm, model in models.items():
        selected = HEAD_KEYS if arm == "Head-All" else HEAD_KEYS[:1]
        after = head_state(model)
        source = model.state_dict()
        if (any(not torch.equal(value, source[key]) for key, value in seed_model.state_dict().items() if key not in selected)
                or any(not after[key].isfinite().all().item() or torch.equal(initial[key], after[key]) for key in selected)):
            raise ValueError(f"Unexpected parameter changes in {arm}")
        folder = work / arm
        folder.mkdir()
        checkpoint = folder / "head.pth"
        torch.save(dict(architecture=SCFR.ARCHITECTURE, parent_sha256=record["checkpoint_sha256"], arm=arm,
                        weights={key: after[key] for key in selected}), checkpoint)
        write_csv(folder / "updates.csv", ("update", *LOSSES, "rms_from_scfr_j", "preclip_grad_norm"), traces[arm])
        out_folder = output / arm
        write_json(folder / "run_metadata.json", dict(arm=arm, checkpoint=(out_folder / checkpoint.name).as_posix(),
            checkpoint_sha256=sha256_file(checkpoint), parent_checkpoint=record["checkpoint"],
            parent_checkpoint_sha256=record["checkpoint_sha256"], split_manifest=(output / split_file.name).as_posix(),
            split_manifest_sha256=sha256_file(split_file), updates=UPDATES, samples=SAMPLES,
            trainable_keys=selected, trainable_parameters=sum(after[key].numel() for key in selected),
            learning_rates={key: LR[key] for key in selected}, weight_decay=config["weight_decay"],
            adamw_betas=v1.BETAS, accumulation_steps=ACCUM, batch_size=config["batch_size"],
            augmentation_seed=config["seed"], dataset_config=config["dataset_config"], clip_grad=config["clip_grad"],
            lambda_r=REL_WEIGHT, gradient_weight=10., precision="bf16_forward_fp32_loss", device=device_identity(device),
            head_change=head_geometry(initial, after), metrics=dict(zip(LOSSES, np.mean(traces[arm], axis=0)[1:5].tolist())),
            p0_metadata_sha256=sha256_file(P0), source_sha256={file: sha256_file(Path(file)) for file in SOURCES}))


def restore_head(model, record, arm, parent):
    path = Path(record["checkpoint"])
    if sha256_file(path) != record["checkpoint_sha256"]:
        raise ValueError(f"Readout checkpoint hash mismatch: {arm}")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    expected = set(HEAD_KEYS if arm == "Head-All" else HEAD_KEYS[:1])
    if ((saved["architecture"], saved["arm"], saved["parent_sha256"]) != (SCFR.ARCHITECTURE, arm, parent)
            or set(saved["weights"]) != expected or record["parent_checkpoint_sha256"] != parent):
        raise ValueError(f"Readout does not match its frozen parent: {arm}")
    state = model.state_dict()
    state.update(saved["weights"])
    model.load_state_dict(state, strict=True)


def assess(series, ids, losses):
    comparisons = pair_table(series, [(BASE, arm) for arm in ARMS] + [("Head-Side", "Head-All")])
    output = {}
    for arm in ARMS:
        paired = comparisons[(BASE, arm)]
        ms = reference.ms_screen_comparison(series["MS_SSIM"], ids, BASE, arm)
        paired["MS_SSIM"] = ms["stats"]
        structure = {key: dict(target=bound, reaches_target=paired[key]["candidate"] is not None and
                              paired[key]["candidate"] >= bound and paired[key]["ci95"] is not None and
                              paired[key]["ci95"][0] > 0) for key, bound in STRUCTURE.items()}
        guard = {key: paired[key]["candidate"] is not None and (paired[key]["candidate"] <= bound if key == "Nabf" else
                 paired[key]["candidate"] >= bound) for key, bound in FIDELITY.items()}
        optical = {key: paired[key]["delta"] is not None and paired[key]["delta"] >= 0. for key in OPTICAL}
        structural = (sum(x["reaches_target"] for x in structure.values()) >= 2 and
                      any(structure[key]["reaches_target"] for key in ("CC", "MS_SSIM")))
        mask = np.isfinite(losses[BASE]) & np.isfinite(losses[arm])
        loss_stats = paired_stats(losses, mask, BASE, arm)
        declining = []
        for key in (*STRUCTURE, *FIDELITY, *OPTICAL):
            ci = paired[key]["ci95"]
            if ci is not None and (ci[0] > 0 if key == "Nabf" else ci[1] < 0):
                declining.append(key)
        loss_ci = loss_stats["ci95"]
        output[arm] = dict(passed=ms["eligible"] and structural and all(guard.values()) and all(optical.values()),
                           structural=structure, structure_gate=structural, fidelity=guard, optical_retained=optical,
                           fixed_e2_ms_ssim=ms, paired_scfr_j=paired, paired_output_loss=loss_stats,
                           significant_quality_declines=declining,
                           loss_down_quality_decline=bool(loss_ci is not None and loss_ci[1] < 0 and declining))
    return output, {f"{a}_vs_{b}": paired for (a, b), paired in comparisons.items()}


@torch.inference_mode()
def evaluate(work, trained, record, state, device):
    archive_record, _, pool, manifest, archived, _, cache = p0.load_reference()
    if archive_record["checkpoint_sha256"] != record["checkpoint_sha256"]:
        raise ValueError("The archived reference uses a different SCFR-J checkpoint")
    baseline = SCFR().to(device).eval().requires_grad_(False)
    baseline.load_state_dict(state, strict=True)
    records = {arm: read_json(trained / arm / "run_metadata.json") for arm in ARMS}
    train_manifest = trained / "split_manifest.json"
    expected_pairs, _, config = training_subset(record)
    expected_split = dict(train=[pair[0].stem for pair in expected_pairs], val=[], test=[])
    saved_split = read_json(train_manifest)
    if (saved_split.get("selection") != "prefix_of_original_scfr_j_training_order" or
            saved_split.get("parent_train_order_sha256") != config["train_order_sha256"] or
            saved_split.get("splits") != expected_split or saved_split.get("splits_sha256") != digest_splits(expected_split)):
        raise ValueError("P1 requires the first 800 pairs in SCFR-J's original order")
    if any(row["samples"] != SAMPLES or row["updates"] != UPDATES or
           row["split_manifest_sha256"] != sha256_file(train_manifest) for row in records.values()):
        raise ValueError("P1 readouts do not share the fixed 800-scene training subset")
    models = {arm: deepcopy(baseline) for arm in ARMS}
    for arm, model in models.items():
        restore_head(model, records[arm], arm, record["checkpoint_sha256"])
    original, relation = DirectFusionLosses().to(device), MCRLV2Loss().to(device)
    threshold = record["matched_training"]["dataset_config"]["invalid_threshold"]
    ids = list(pool)
    results = {BASE: [archived[scene] for scene in ids], **{arm: [] for arm in ARMS}}
    diagnostic_rows = []
    losses = {arm: [] for arm in results}
    for index, scene in enumerate(ids, 1):
        _, sar_u8, ycc, (optical, sar) = source_pair(pool[scene], device)
        valid = torch.as_tensor(sar_u8 > threshold, device=device)[None, None]
        features = backbone(baseline, optical, sar)
        normal = baseline.head(features).sigmoid()
        baseline_values = loss_values(objective(original, relation, normal, optical, sar, valid))
        for arm, model in ((BASE, baseline), *models.items()):
            fused = normal if arm == BASE else model.head(features).sigmoid()
            values = baseline_values if arm == BASE else loss_values(objective(original, relation, fused, optical, sar, valid))
            losses[arm].append(values[-1])
            logits = logit_parts(model, features)
            diagnostic_rows.append((scene, arm, rms(fused - normal), *(rms(part) for part in logits), *values,
                                    *(a - b for a, b in zip(values, baseline_values))))
            if arm != BASE:
                results[arm].append(score(quantize(fused), ycc[:, :, 0], sar_u8))
        if index == 1 or index % 25 == 0:
            print(f"P1 val200 {index}/{len(ids)}", flush=True)
    for name in results:
        (work / name).mkdir()
    contrasts = [(BASE, arm) for arm in ARMS] + [("Head-Side", "Head-All")]
    summaries = summarize(work, ids, results, contrasts, diagnostic_fields=(), source_metrics=PAIR_FIELDS)
    series = metric_series(results)
    e2_source = p0.ARCHIVED / reference.E2 / "metrics.csv"
    series["MS_SSIM"][reference.E2] = np.asarray([p0.metrics_from(row, ("MS_SSIM",))[0] for row in
                                                 p0.ordered_rows(e2_source, ids)], dtype=float)
    findings, comparisons = assess(series, ids, {arm: np.asarray(values) for arm, values in losses.items()})
    if findings["Head-Side"]["passed"]:
        decision = "continue_shared_source_readout"
    elif findings["Head-All"]["passed"]:
        decision = "study_joint_readout"
    else:
        decision = "stop_scfr_residual_reconstruction"
    write_json(work / "acceptance.json", findings)
    write_json(work / "decision.json", dict(route=decision, arms={arm: dict(passed=row["passed"],
        loss_down_quality_decline=row["loss_down_quality_decline"]) for arm, row in findings.items()}))
    write_json(work / "matched_pairs.json", comparisons)
    write_json(work / "registry_metrics.json", summaries)
    write_csv(work / "readout_diagnostics.csv", ("image", "arm", "rms_from_baseline", *(f"logit_rms_{side}" for side in SIDES),
              *LOSSES, *(f"delta_{name}" for name in LOSSES)), diagnostic_rows)
    write_json(work / "run_metadata.json", dict(scene_ids=ids, split_manifest=manifest.as_posix(),
        split_manifest_sha256=sha256_file(manifest), checkpoints={BASE: record, **records}, metric_profile=p0.DEFAULT_PROFILE,
        output_policy=p0.POLICY, inference_precision="fp32", device=device_identity(device), sar_invalid_threshold=threshold,
        archived_inputs={file.as_posix(): sha256_file(file) for file in (*cache, e2_source)},
        source_sha256={file: sha256_file(Path(file)) for file in SOURCES}))


def register(output, stage):
    tag = hashlib.sha256(output.as_posix().encode()).hexdigest()[:12].upper()
    entries = []
    group = f"QXS-E2-SCFR-J-P1-{stage}-{tag}"
    if stage == "train":
        for arm in ARMS:
            folder = output / arm
            metadata = folder / "run_metadata.json"
            record = read_json(metadata)
            provenance = {key: record[key] for key in ("checkpoint", "checkpoint_sha256", "parent_checkpoint",
                "parent_checkpoint_sha256", "split_manifest", "split_manifest_sha256")}
            metrics = record["metrics"]
            identifier = f"{group}-{arm}"
            entries.append(dict(id=identifier, comparable_group=identifier, method=arm, dataset="QXS-SAROPT",
                task="training", status="training_complete", split="train", offset=0, sample_count=record["samples"],
                result_dir=folder.as_posix(), metadata_path=metadata.as_posix(), metric_profile="training_loss",
                output_policy="float_loss", metrics=metrics, **provenance,
                metric_source=dict(type="json_paths", path=metadata.as_posix(), paths={key: ["metrics", key] for key in metrics})))
    else:
        metadata = output / "run_metadata.json"
        record = read_json(metadata)
        source = output / "registry_metrics.json"
        for arm, metrics in read_json(source).items():
            folder = output / arm
            row = record["checkpoints"][arm]
            keys = ("checkpoint", "checkpoint_sha256")
            if arm != BASE:
                keys += ("parent_checkpoint", "parent_checkpoint_sha256")
            provenance = {key: row[key] for key in keys}
            entries.append(dict(id=f"{group}-{arm}", comparable_group=group, method=arm, dataset="QXS-SAROPT",
                task="validation", status="validation_complete", split="val", offset=0,
                sample_count=len(record["scene_ids"]), selected_scene_ids=record["scene_ids"], result_dir=folder.as_posix(),
                metadata_path=metadata.as_posix(), raw_metrics=(folder / "metrics.csv").as_posix(),
                split_manifest=record["split_manifest"], split_manifest_sha256=record["split_manifest_sha256"],
                metric_profile=p0.DEFAULT_PROFILE, output_policy=p0.POLICY, metrics=metrics, **provenance,
                metric_source=dict(type="json_paths", path=source.as_posix(), paths={key: [arm, key] for key in metrics})))
    register_many_safely(entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("train", "evaluate"), required=True)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--from-run", type=Path)
    parser.add_argument("--register-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir or (TRAIN if args.mode == "train" else VALIDATION)
    if args.register_only:
        register(output, args.mode)
        return
    if args.mode == "train" and args.from_run is not None:
        parser.error("Training always starts from the archived SCFR-J checkpoint")
    if not torch.cuda.is_available() or (args.mode == "train" and not torch.cuda.is_bf16_supported()):
        parser.error("CUDA is required; training also requires BF16")
    use_fp32()
    device = torch.device(args.device)
    record, state = read_parent()
    work = begin_run(output)
    if args.mode == "train":
        write_training(work, output, record, state, device)
    else:
        evaluate(work, args.from_run or TRAIN, record, state, device)
    work.rename(output)
    register(output, args.mode)


if __name__ == "__main__":
    main()
