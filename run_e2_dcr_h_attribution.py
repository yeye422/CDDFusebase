"""Frozen-backbone E2-H / DCR-H controls with the original E2 objective."""

import argparse
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from direct_fusion import DirectFusionCDDFuse
from e2_dcr_v32_full import FullDCRV32, coarse_features
from e2_dcr_v32_full_evaluation import MATURE, OUTPUT_POLICY, baseline_coverage, compose_output, read_scores
from rjrf_evaluation import confidence_interval
from run_dcfd_frozen import quantize, source_pair
from run_e2_aspr_pilot import METRICS, summarize, write_csv
from run_e2_dcr_v32_full import (ACCUM, BATCH, DATA, DATASET, GROUP as J_GROUP, MANIFEST, OUTPUT as J_OUTPUT, SEED,
                                VAL200, epoch_dir as j_epoch_dir, load_parent, model_for, optimizer_for, predict,
                                protocol_for, register_results, set_epoch_rates, training_protocol)
from run_e2_drpr_pilot import register_many_safely
from run_e2_iccr_screen import PAIR_FIELDS, score
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import checked, loader, pending
from run_qxs_reference_test1000 import read_json, write_json
from train_direct_fusion import DirectFusionLosses, sha256_file
from train_lwpd import set_seed
from utils.dataset_os import manifest_pairs
from utils.fusion_metrics import DEFAULT_PROFILE

SCRIPT = Path(__file__).resolve()
MODEL_ROOT = Path("models/e2_dcr_h_attribution_v1") / f"seed{SEED}"
OUTPUT = Path("test_result/e2_dcr_h_attribution_v1")
GROUP = f"QXS-E2-DCR-H-ATTRIBUTION-V1-SEED{SEED}"
MATCH = {"E2-H": "E2-J", "DCR-H": "DCR-J"}
FIELDS = ("total", "intensity", "gradient", "source_reconstruction")


def dcr_decode(model, encoded, valid):
    # Decode exactly the archived full-state architecture from an existing encoding.
    p = model.pyramid
    with torch.autocast(valid.device.type, enabled=False):
        full = torch.cat(encoded, dim=1).float()
        middle, m1 = p.down(full, valid)
        coarse, m2 = coarse_features(p, full, middle, valid, m1)
    base_hidden, base = model.refine_base(model.project(coarse, 0), m2)
    base_context = p.up(base_hidden.float(), m2, m1)
    base_image = p.up(base, m2, m1)
    mid_hidden, r1 = model.middle(model.project(middle, 1), (base_context, base_image), m1)
    mid_image = p.up(base_image + torch.where(m1, r1, 0.), m1, valid)
    upstream = (p.up(mid_hidden.float(), m1, valid), p.up(base_context, m1, valid), mid_image)
    _, r0 = model.fine(model.project(full, 2), upstream, valid)
    return mid_image + r0


def outputs(model, optical, sar, valid):
    masked_sar = torch.where(valid, sar, 0.)
    # Both arms start from the same frozen backbone and augmented inputs as J.
    with torch.no_grad():
        bo, do, bs, ds = DirectFusionCDDFuse.encode_pair(model, optical, masked_sar)
    if isinstance(model, FullDCRV32):
        raw = dcr_decode(model, (bo, do, bs, ds), valid)
        optical_hat = dcr_decode(model, (bo, do, bo, do), torch.ones_like(valid))
        sar_hat = dcr_decode(model, (bs, ds, bs, ds), valid)
    else:
        encoded, _ = model.prepare_fusion_inputs((bo, do, bs, ds), masked_sar)
        raw = model.reconstruct(optical, *model.fuse_features(*encoded))
        optical_hat = model.reconstruct(optical, bo, do)
        sar_hat = model.reconstruct(sar, bs, ds)
    return raw, optical_hat, sar_hat


def objective(model, criterion, optical, sar, valid, protocol):
    with torch.autocast(optical.device.type, dtype=torch.bfloat16):
        raw, optical_hat, sar_hat = outputs(model, optical, sar, valid)
    fusion, intensity, gradient = criterion.fusion(optical, sar, raw, valid, protocol["gradient_weight"])
    reconstruction = .5 * (criterion.reconstruction(optical, optical_hat)
                            + criterion.reconstruction(sar, sar_hat, valid.float()))
    return (fusion + protocol["reconstruction_weight"] * reconstruction, intensity, gradient, reconstruction), raw


def protocol_for_h(parent, parent_record):
    args = parent["args"]
    if (args.get("gradient_loss", "baseline") != "baseline" or args.get("structure_weight", 0.)
            or (args["gradient_weight"], args["reconstruction_weight"]) != (10., .1)):
        raise ValueError("Unexpected mature E2 objective")
    joint = training_protocol(protocol_for(parent_record))
    return dict({key: joint[key] for key in ("split_manifest", "split_manifest_sha256", "parent_checkpoint",
                                             "parent_checkpoint_sha256")}, matched_j_protocol=joint,
                objective="original_e2_intensity_gradient_and_source_reconstruction",
                gradient_weight=float(args["gradient_weight"]), reconstruction_weight=float(args["reconstruction_weight"]),
                max_frozen_epochs=2, source_sha256_h={name: sha256_file(Path(name)) for name in
                    (SCRIPT.name, "train_direct_fusion.py", "train_lwpd.py", "utils/legacy_dssim.py", "run_e2_dcr_v32_full.py")})


def save_dir(arm, epoch):
    return MODEL_ROOT / arm / f"epoch_{epoch:03d}"


def restore_h(model, arm, epoch, protocol, device, optimizer=None):
    folder = save_dir(arm, epoch)
    record = read_json(folder / "run_metadata.json")
    path = folder / "checkpoint.pth"
    if (record["protocol"], record["arm"], record["epoch"], record["checkpoint_sha256"]) != (
            protocol, arm, epoch, sha256_file(path)):
        raise ValueError(f"Mismatched H checkpoint: {path}")
    state = torch.load(path, map_location=device if optimizer is not None else "cpu", weights_only=True)
    model.load_state_dict(state["model"], strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer"])
    return record


def locked_order(pairs, epoch, joint):
    seed = SEED + epoch - 1
    indexes = torch.randperm(len(pairs), generator=torch.Generator().manual_seed(seed)).tolist()
    ordered = [pairs[index] for index in indexes]
    ids = [pair[0].stem for pair in ordered]
    for name in MATCH.values():
        folder = j_epoch_dir(name, epoch)
        record = read_json(folder / "run_metadata.json")
        expected = (joint, "p1", 8000, 1000, {"reconstruction": 1e-4})
        if (record["protocol"], record["stage"], record["samples"], record["updates"], record["learning_rates"]) != expected:
            raise ValueError(f"J training conditions changed: {folder}")
        if read_json(folder / "scene_order.json") != ids:
            raise ValueError(f"J scene order differs: {folder}")
    return ordered, ids


def component_gradient(value, parameters):
    gradients = torch.autograd.grad(value, parameters, retain_graph=True, allow_unused=True)
    norms = [g.detach().float().norm() for g in gradients if g is not None]
    return torch.stack(norms).norm().item() if norms else 0.


def train_epoch(model, criterion, ordered, optimizer, protocol, device):
    parameters = optimizer.param_groups[0]["params"]
    optimizer.zero_grad(set_to_none=True)
    totals = torch.zeros(len(FIELDS), device=device)
    logs, gradient_logs = [], []
    for step, (o, s, mask, ids) in enumerate(loader(ordered, dict(dataset_config=DATASET, batch_size=BATCH)), 1):
        o, s, valid = o.to(device, non_blocking=True), s.to(device, non_blocking=True), mask.to(device, non_blocking=True).bool()
        values, _ = objective(model, criterion, o, s, valid, protocol)
        total, intensity, gradient, reconstruction = values
        totals += torch.stack([x.detach() for x in values]) / ACCUM
        if step == 1 or step % (100 * ACCUM) == 0:
            weighted = (intensity, protocol["gradient_weight"] * gradient, protocol["reconstruction_weight"] * reconstruction)
            norms = [component_gradient(x, parameters) for x in weighted]
            checked(tuple(total.new_tensor(norm) for norm in norms), ids)
            gradient_logs.append((step, *norms))
        (total / ACCUM).backward()
        if step % ACCUM == 0:
            update = step // ACCUM
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True).item()
            logs.append((update, *checked(tuple(totals), ids).tolist(), norm))
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            totals.zero_()
            if update == 1 or update % 100 == 0:
                print(f"update {update}/1000", flush=True)
    if len(logs) != 1000:
        raise ValueError("Expected 1000 optimizer updates")
    return logs, gradient_logs


def register_training(record):
    path = Path(record["checkpoint"]).parent
    uid = f"{GROUP}-train-e{record['epoch']:03d}-{record['arm']}"
    meta = (path / "run_metadata.json").as_posix()
    provenance = {name: record["protocol"][name] for name in
                  ("split_manifest", "split_manifest_sha256", "parent_checkpoint", "parent_checkpoint_sha256")}
    register_many_safely([dict(id=uid, comparable_group=uid, dataset="QXS-SAROPT", split="train", offset=0,
        sample_count=record["samples"], task="training", status="training_complete", method=record["arm"],
        result_dir=path.as_posix(), metadata_path=meta, checkpoint=record["checkpoint"],
        checkpoint_sha256=record["checkpoint_sha256"], metric_profile="training_loss", output_policy="float_loss",
        metrics=record["metrics"], metric_source=dict(type="json_paths", path=meta,
             paths={key: ["metrics", key] for key in record["metrics"]}), **provenance)])


def train(arms, epoch, parent, joint, protocol, device):
    pairs = manifest_pairs(DATA, MANIFEST)[0]["train"]
    ordered, ids = locked_order(pairs, epoch, joint)
    criterion = DirectFusionLosses().to(device)
    for arm in arms:
        model = model_for(MATCH[arm], parent, device).train()
        optimizer = optimizer_for(model, joint=False)
        final = save_dir(arm, epoch)
        if final.exists():
            record = restore_h(model, arm, epoch, protocol, device)
        else:
            if epoch == 2:
                restore_h(model, arm, 1, protocol, device, optimizer)
            rates = set_epoch_rates(optimizer, epoch)
            set_seed(SEED + epoch - 1)
            print(f"{arm} original E2 objective / epoch {epoch}", flush=True)
            start = perf_counter()
            logs, gradients = train_epoch(model, criterion, ordered, optimizer, protocol, device)
            torch.cuda.synchronize(device)
            elapsed = perf_counter() - start
            if any(not p.isfinite().all().item() for p in model.parameters()):
                raise FloatingPointError(f"{arm} produced non-finite parameters")
            if any(not torch.equal(value.cpu(), parent["model"][name]) for name, value in model.state_dict().items()
                   if name.startswith(("encoder.", "lwpd."))):
                raise ValueError(f"{arm} changed the frozen Encoder or LWPD")
            work = pending(final)
            path = work / "checkpoint.pth"
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict()), path)
            write_csv(work / "updates.csv", ("update", *FIELDS, "preclip_gradient"), logs)
            write_csv(work / "sampled_gradients.csv", ("microbatch", "intensity", "weighted_gradient",
                                                        "weighted_source_reconstruction"), gradients)
            write_json(work / "scene_order.json", ids)
            record = dict(arm=arm, epoch=epoch, protocol=protocol, samples=len(ids), updates=len(logs),
                          checkpoint=(final / path.name).as_posix(), checkpoint_sha256=sha256_file(path),
                          learning_rates=rates, training_seconds=elapsed,
                          metrics={name: sum(row[i] for row in logs) / len(logs) for i, name in enumerate(FIELDS, 1)})
            write_json(work / "run_metadata.json", record)
            work.rename(final)
        register_training(record)
        del optimizer, model


def evaluate_rows(model, pairs, device):
    rows = []
    with torch.inference_mode():
        for i, pair in enumerate(pairs, 1):
            _, sar_u8, ycc, (o, s) = source_pair(pair, device)
            valid = s > DATASET["invalid_threshold"]
            raw, _ = predict(model, o, s, valid)
            rows.append(score(quantize(compose_output(raw, o, valid)), ycc[..., 0], sar_u8))
            if i == 1 or i % 50 == 0:
                print(f"val200 {i}/{len(pairs)}", flush=True)
    return rows


def factorial_rows(results):
    values = {arm: np.asarray([(*r[0], *r[1]) for r in rows], dtype=np.float64) for arm, rows in results.items()}
    common = np.isfinite(np.stack(list(values.values()))).all(axis=0)
    for index, metric in enumerate((*METRICS, *PAIR_FIELDS)):
        valid = common[:, index]
        e2h, dcrh, e2j, dcrj = (values[arm][valid, index] for arm in ("E2-H", "DCR-H", "E2-J", "DCR-J"))
        architecture_h, architecture_j = dcrh - e2h, dcrj - e2j
        supervision_e2, supervision_dcr = e2h - e2j, dcrh - dcrj
        interaction = architecture_h - architecture_j
        count = len(interaction)
        means = tuple(float(v.mean()) for v in (architecture_h, architecture_j, supervision_e2,
                                                supervision_dcr, interaction)) if count else (None,) * 5
        interval = confidence_interval(interaction) if count else None
        yield metric, count, *means, *(interval or (None, None))


def validate(arms, epoch, parent, joint, protocol, device):
    directory = OUTPUT / f"epoch_{epoch:03d}" / ("val200_" + "_".join(arms))
    group = f"{GROUP}-e{epoch:03d}-{directory.name}"
    if directory.exists():
        meta = read_json(directory / "run_metadata.json")
        if (meta["group"], meta["protocol"]) != (group, protocol) or any(
                sha256_file(directory / f) != h for f, h in meta["artifact_sha256"].items()):
            raise ValueError("Archived comparison provenance mismatch")
        register_results(directory, meta)
        return
    archived = J_OUTPUT / f"epoch_{epoch:03d}" / "val200_analytic"
    meta = read_json(archived / "run_metadata.json")
    pairs = manifest_pairs(DATA, VAL200)[0]["val"]
    ids = [pair[0].stem for pair in pairs]
    if (len(ids), meta["scene_ids"], meta["epoch"], meta["protocol"], meta["metric_profile"], meta["output_policy"],
            meta["split_manifest_sha256"], meta["group"]) != (
            200, ids, epoch, joint, DEFAULT_PROFILE, OUTPUT_POLICY, sha256_file(VAL200),
            f"{J_GROUP}-val200_analytic-epoch{epoch:03d}"):
        raise ValueError("Archived J comparisons do not match the fixed validation protocol")
    references = (MATURE, *MATCH.values())
    results = read_scores(archived, references, ids)
    records = {name: meta["checkpoint_records"][name] for name in references}
    for name, checkpoint in records.items():
        if sha256_file(Path(checkpoint["checkpoint"])) != checkpoint["checkpoint_sha256"]:
            raise ValueError(f"Archived {name} checkpoint differs")
    for arm in arms:
        model = model_for(MATCH[arm], parent, device).eval()
        records[arm] = restore_h(model, arm, epoch, protocol, device)
        results[arm] = evaluate_rows(model, pairs, device)
        del model
    work = pending(directory)
    for name in results:
        (work / name).mkdir()
    contrasts = [(MATCH[arm], arm) for arm in arms] + [(MATURE, arm) for arm in arms] + [("E2-J", "DCR-J")]
    if len(arms) == 2:
        contrasts.append(("E2-H", "DCR-H"))
    metrics = summarize(work, ids, results, contrasts, diagnostic_fields=(), source_metrics=PAIR_FIELDS)
    if len(arms) == 2:
        write_csv(work / "factorial_contrasts.csv", ("metric", "common_count", "DCR_minus_E2_under_H",
                  "DCR_minus_E2_under_J", "H_minus_J_on_E2", "H_minus_J_on_DCR",
                  "difference_of_architecture_contrasts", "ci_low", "ci_high"), factorial_rows(results))
    fixed = read_json(archived / "fixed_baseline_ms_ssim.json")
    write_json(work / "newly_invalid_ms_ssim.json", baseline_coverage(ids, fixed, results))
    sources = [archived / "run_metadata.json", archived / "fixed_baseline_ms_ssim.json",
               *(archived / name / file for name in references for file in ("metrics.csv", "diagnostics.csv"))]
    record = dict(group=group, epoch=epoch, protocol=protocol, scene_ids=ids, metrics=metrics,
                  checkpoint_records=records, split_manifest=VAL200.as_posix(), split_manifest_sha256=sha256_file(VAL200),
                  metric_profile=DEFAULT_PROFILE, output_policy=OUTPUT_POLICY, inference_precision="fp32",
                  sources_sha256={p.as_posix(): sha256_file(p) for p in sources},
                  artifact_sha256={p.relative_to(work).as_posix(): sha256_file(p)
                                   for p in sorted(work.rglob("*")) if p.is_file()})
    write_json(work / "run_metadata.json", record)
    work.rename(directory)
    register_results(directory, record)


def smoke(parent, protocol, device):
    pairs = manifest_pairs(DATA, MANIFEST)[0]["train"][:1]
    set_seed(SEED)
    o, s, mask, ids = next(iter(loader(pairs, dict(dataset_config=DATASET, batch_size=1))))
    o, s, valid = (x.repeat(BATCH, 1, 1, 1).to(device) for x in (o, s, mask.bool()))
    criterion = DirectFusionLosses().to(device)
    for arm, source in MATCH.items():
        model = model_for(source, parent, device).train()
        params = optimizer_for(model, joint=False).param_groups[0]["params"]
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
            original, _ = predict(model, o, s, valid)
        torch.cuda.reset_peak_memory_stats(device)
        values, raw = objective(model, criterion, o, s, valid, protocol)
        torch.testing.assert_close(raw, original, atol=0., rtol=0.)
        numeric = checked(values, ids).tolist()
        norms = [component_gradient(loss, params) for loss in values[1:]]
        values[0].backward()
        total = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True).item()
        if not total or any(p.grad is not None for module in (model.encoder, model.lwpd) for p in module.parameters()):
            raise ValueError(f"{arm} failed the frozen-backbone gradient check")
        print(f"{arm}: exact fused output, losses={numeric}, component_gradients={norms}, "
              f"peak={torch.cuda.max_memory_allocated(device) / 2**20:.0f} MiB", flush=True)
        del model, params, original, raw, values
        torch.cuda.empty_cache()


def main():
    os.chdir(SCRIPT.parent)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="p1", choices=("p0", "p1", "p2"))
    parser.add_argument("--device", default="cuda", choices=("cuda",))
    parser.add_argument("--arm", choices=tuple(MATCH), action="append")
    args = parser.parse_args()
    if (args.stage == "p2") != bool(args.arm):
        parser.error("Choose the arms to continue with --arm only for p2")
    device = cuda_device(args.device)
    parent, record = load_parent()
    protocol = protocol_for_h(parent, record)
    if args.stage == "p0":
        smoke(parent, protocol, device)
        return
    joint = training_protocol(protocol_for(record))
    epoch = 1 if args.stage == "p1" else 2
    arms = tuple(arm for arm in MATCH if not args.arm or arm in args.arm)
    train(arms, epoch, parent, joint, protocol, device)
    validate(arms, epoch, parent, joint, protocol, device)


if __name__ == "__main__":
    main()
