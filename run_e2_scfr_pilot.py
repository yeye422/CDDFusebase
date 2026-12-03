"""Calibrate, train and evaluate the two matched SCFR arms on QXS-SAROPT."""

import argparse
import hashlib
import random
from pathlib import Path

import numpy as np
import torch

import run_e2_mcrl_pilot as v1
import run_e2_mcrl_v2_pilot as v2
from diagnose_e2_v2h_supervision import ARCHIVE, begin_run, device_identity, use_fp32
from e2_mcrl_v2_loss import MCRLV2Loss
from e2_scfr import SCFR
from e2_scfr_diagnostics import accumulate_gradients, gradient_summary, logit_parts, shared_parameters
from e2_scfr_loss import SourceRecovery
from run_e2_aspr_pilot import write_csv
from run_e2_drpr_pilot import register_many_safely
from run_qxs_reference_test1000 import read_json, write_json
from train_direct_fusion import DirectFusionLosses, sha256_file


ARMS = ("SCFR-A", "SCFR-J")
ROOT = Path("models/e2_scfr_v1/seed42")
OUTPUT = Path("test_result/e2_scfr_v1/val200")
NEW_LR = 1e-4
INIT_MAX_RMS = .005
AUX_RATIO = .25
LOSS_FIELDS = ("total", "intensity", "gradient", "relation", "recover_O", "recover_S")
GRAD_FIELDS = ("out_norm", "optical_norm", "sar_norm", "cos_out_optical", "cos_out_sar")
SOURCES = ("run_e2_scfr_pilot.py", "e2_scfr.py", "e2_scfr_projection.py", "e2_scfr_loss.py",
           "e2_scfr_diagnostics.py", "e2_scfr_evaluation.py", "e2_mcrl_loss.py", "e2_mcrl_v2_loss.py",
           "e2_mcrl_v31_loss.py", "run_e2_mcrl_pilot.py", "run_e2_mcrl_v2_pilot.py", "run_e2_gradient_weight_pilot.py",
           "direct_fusion.py", "net.py", "lwpd.py", "train_direct_fusion.py", "utils/dataset_os.py")


def source_hashes():
    return {path: sha256_file(Path(path)) for path in SOURCES}


def matched_inputs(device):
    state, config, pairs, _ = v1.matched.inputs(device)
    v1.verify_protocol(state, config)
    archived = read_json(ARCHIVE)["checkpoints"]["V2-H"]
    historic_path = Path(archived["training_metadata"])
    if sha256_file(historic_path) != archived["training_metadata_sha256"]:
        raise ValueError("Archived V2-H training metadata changed")
    historic = read_json(historic_path)["protocol"]
    settings = historic["base"]["matched_training"]
    fields = ("parent_checkpoint_sha256", "split_manifest_sha256", "samples", "updates", "seed", "precision",
              "learning_rates", "batch_size", "accumulation_steps", "weight_decay", "clip_grad", "dataset_config",
              "train_order_sha256")
    if (any(settings[key] != config[key] for key in fields) or
            (historic["gradient_weight"], historic["lambda_r"], historic["lambda_d"]) != (10., v2.REL_WEIGHT, 0.)):
        raise ValueError("SCFR inputs differ from the matched V2-H protocol")
    return state, config, pairs


def init_model(state, device, seed):
    v1.matched.trainer.set_seed(seed)
    e2, groups = v1.matched.make_training_model(state, device)
    model = SCFR(e2).to(device)
    recovery = SourceRecovery().to(device)
    additions = tuple(parameter for name, parameter in model.named_parameters() if not name.startswith("e2."))
    groups.append(dict(params=additions, lr=NEW_LR, group_name="scfr"))
    return model, recovery, groups


def fixed_batches(pairs, config):
    lock = read_json(v2.CALIBRATION)["batches"]
    accum = config["accumulation_steps"]
    random.seed(config["seed"])
    batches = list(v1.loader(pairs[:sum(len(row["scene_ids"]) for row in lock)], config))
    if len(batches) != accum * len(lock) or len(lock) != 4:
        raise ValueError("Expected four fixed accumulated calibration batches")
    for start in range(0, len(batches), accum):
        window = batches[start:start + accum]
        ids = [scene for batch in window for scene in batch[3]]
        hashes = [hashlib.sha256(torch.stack(batch[:3]).numpy().tobytes()).hexdigest() for batch in window]
        expected = lock[start // accum]
        if ids != expected["scene_ids"] or hashes != expected["microbatch_sha256"]:
            raise ValueError(f"Unexpected calibration crops or augmentation: {ids}")
    return batches, lock


def batch_on_device(batch, device):
    return tuple(image.to(device, non_blocking=True) for image in batch[:3])


@torch.no_grad()
def calibrate_initial_response(model, batches, device):
    raw = []
    for batch in batches:
        optical, sar, _ = batch_on_device(batch, device)
        streams = model.streams(optical, sar)
        native = logit_parts(model, streams)
        update = logit_parts(model, model.recomposition(streams))
        # The current E2 head has no bias. Remove it from the delta if this changes.
        context_delta = update[1]
        if model.context_head.bias is not None:
            context_delta = context_delta - model.context_head.bias[None, :, None, None]
        raw.append(tuple(x.cpu() for x in (*native, update[0], context_delta, update[2])))
    norms = [(sum((r[i] + r[i + 3]).double().square().sum().item() for r in raw)) ** .5 for i in (0, 2)]
    if not all(np.isfinite(norm) and norm > 0 for norm in norms):
        raise FloatingPointError("SCFR side logits are degenerate at initialization")
    center = (norms[0] * norms[1]) ** .5
    balance = [center / norm for norm in norms]
    for power in range(20):
        factor = .5 ** power
        responses = []
        for o, context, s, do, dc, ds in raw:
            logits = context + factor * (dc + balance[0] * (o + factor * do) + balance[1] * (s + factor * ds))
            responses.extend((logits.sigmoid() - context.sigmoid()).square().mean((1, 2, 3)).sqrt().tolist())
        if max(responses) <= INIT_MAX_RMS * .98:
            break
    else:
        raise ValueError("SCFR could not meet the initial RMS budget")
    for kernel, scale in zip((model.kernel_parts()[0], model.kernel_parts()[2]), balance):
        kernel.mul_(factor * scale)
    model.recomposition[-1].weight.mul_(factor)
    model.recomposition[-1].bias.mul_(factor)
    measured, sides = [], []
    for batch in batches:
        optical, sar, _ = batch_on_device(batch, device)
        baseline = model.e2(optical, sar)
        fused, features = model(optical, sar, return_features=True)
        lo, _, ls = logit_parts(model, features)
        rms = (fused - baseline).square().mean((1, 2, 3)).sqrt().tolist()
        path_rms = torch.stack([value.square().mean((1, 2, 3)).sqrt() for value in (lo, ls)], dim=1).tolist()
        measured.extend(dict(scene=scene, output_rms=value, optical_logit_rms=paths[0], sar_logit_rms=paths[1])
                        for scene, value, paths in zip(batch[3], rms, path_rms))
        sides.extend(path_rms)
    maximum = max(row["output_rms"] for row in measured)
    if not np.isfinite(maximum) or maximum > INIT_MAX_RMS:
        raise ValueError(f"Measured SCFR initial response exceeds {INIT_MAX_RMS}: {maximum}")
    return dict(shrink=factor, balance=balance, max_output_rms=maximum, scenes=measured,
                source_logit_rms=np.sqrt(np.square(sides).mean(axis=0)).tolist())


class Objectives:
    def __init__(self, device):
        self.original = DirectFusionLosses().to(device)
        self.relation = MCRLV2Loss().to(device)

    def __call__(self, model, recovery, inputs):
        optical, sar, valid = inputs
        with torch.autocast(optical.device.type, dtype=torch.bfloat16):
            fused, features = model(optical, sar, return_features=True)
        base, intensity, gradient = self.original.fusion(optical, sar, fused, valid, 10.)
        relation = self.relation(fused, optical, sar, valid, direct_grad=False)[0]["L_sat"]
        output = base + v2.REL_WEIGHT * relation
        if recovery is None:
            source = (None, None)
        else:
            source = recovery(features, optical, sar, valid)
        return output, intensity, gradient, relation, source, features


def calibrate(work, output, state, config, pairs, device):
    model, recovery, _ = init_model(state, device, config["seed"])
    batches, lock = fixed_batches(pairs, config)
    model.eval()
    response = calibrate_initial_response(model, batches, device)
    model.train()
    params = shared_parameters(model)
    objective = Objectives(device)
    accum, readings = config["accumulation_steps"], []
    for index, batch in enumerate(batches):
        if index % accum == 0:
            gradients = [0, 0, 0]
        out, _, _, _, source, _ = objective(model, recovery, batch_on_device(batch, device))
        accumulate_gradients((out, *source), params, gradients, accum)
        if (index + 1) % accum == 0:
            stats = gradient_summary(gradients)
            if not np.isfinite(stats).all() or min(stats[:3]) <= 1e-12:
                raise FloatingPointError("Invalid SCFR auxiliary gradient calibration")
            readings.append(dict(zip(GRAD_FIELDS, stats)))
    ratios = [[row["out_norm"] / (row[key] + 1e-12) for row in readings] for key in GRAD_FIELDS[1:3]]
    weights = (AUX_RATIO * np.median(ratios, axis=1)).tolist()
    checkpoint = work / "initial.pth"
    torch.save(dict(model=model.state_dict(), recovery=recovery.state_dict(), architecture=SCFR.ARCHITECTURE), checkpoint)
    write_json(work / "run_metadata.json", dict(matched_training=config, architecture=SCFR.ARCHITECTURE,
        source_sha256=source_hashes(), init=(output / checkpoint.name).as_posix(), init_sha256=sha256_file(checkpoint),
        device=device_identity(device), effective_batches=lock, response=response, weights=weights,
        gradient_calibration=readings, lambda_r=v2.REL_WEIGHT,
        train_only_parameters=sum(x.numel() for x in recovery.parameters()),
        inference_parameters=sum(x.numel() for x in model.parameters()), e2_parameters=sum(x.numel() for x in model.e2.parameters())))


def run_training(work, output, arm, state, config, pairs, device, calibration):
    model, recovery, groups = init_model(state, device, config["seed"])
    initial = torch.load(calibration["init"], map_location="cpu", weights_only=True)
    model.load_state_dict(initial["model"], strict=True)
    if arm == "SCFR-J":
        recovery.load_state_dict(initial["recovery"], strict=True)
        groups.append(dict(params=tuple(recovery.parameters()), lr=NEW_LR, group_name="recovery"))
    else:
        recovery = None
    model.train()
    params = shared_parameters(model)
    optimizer = torch.optim.AdamW(groups, betas=v1.BETAS, weight_decay=config["weight_decay"])
    parameters = tuple(p for group in groups for p in group["params"])
    objectives = Objectives(device)
    weights = calibration["weights"]
    accum = config["accumulation_steps"]
    totals = torch.zeros(len(LOSS_FIELDS), device=device)
    logs, ids = [], []
    optimizer.zero_grad(set_to_none=True)
    random.seed(config["seed"])
    for index, batch in enumerate(v1.loader(pairs, config)):
        update = index // accum + 1
        log_update = update == 1 or update % 100 == 0
        if index % accum == 0:
            window = torch.zeros_like(totals)
            contributions = torch.zeros(3, device=device)
            gradients = [0, 0, 0]
        ids.extend(batch[3])
        out, intensity, grad, relation, source, features = objectives(model, recovery, batch_on_device(batch, device))
        total = out if recovery is None else out + sum(w * value for w, value in zip(weights, source))
        values = torch.stack((total, intensity, grad, relation, *(out.new_tensor(0.) if x is None else x for x in source)))
        window += values.detach() / accum
        if log_update:
            with torch.no_grad():
                logits = logit_parts(model, features.detach().float())
                contributions += torch.stack([value.square().mean() for value in logits]) / accum
            if recovery is not None:
                accumulate_gradients((out, *source), params, gradients, accum, retain_graph=True)
        (total / accum).backward()
        if (index + 1) % accum:
            continue
        if not window.isfinite().all().item():
            raise FloatingPointError(f"Non-finite {arm} loss at update {update}")
        preclip = torch.nn.utils.clip_grad_norm_(parameters, config["clip_grad"], error_if_nonfinite=True)
        if log_update:
            path_norms = [torch.linalg.vector_norm(v1.vectors(tuple(p.grad for p in module.parameters()))).item()
                          for module in (model.optical, model.sar)]
            diagnostics = gradient_summary(gradients) if recovery is not None else (None,) * len(GRAD_FIELDS)
            logs.append((update, *window.tolist(), preclip.item(), *path_norms, *contributions.sqrt().tolist(), *diagnostics))
            print(f"{arm} {update}/{config['updates']}", flush=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        totals += window
    if (ids != [pair[0].stem for pair in pairs] or len(ids) != config["samples"]
            or {int(row["step"].item()) for row in optimizer.state.values()} != {config["updates"]}
            or not all(p.isfinite().all().item() for p in parameters)):
        raise ValueError(f"{arm} did not finish the matched training budget")
    saved = work / "epoch_001.pth"
    # The inference state has no training-only heads.
    torch.save(dict(model=model.state_dict(), architecture=SCFR.ARCHITECTURE, arm=arm, epoch=1), saved)
    if recovery is not None:
        torch.save(recovery.state_dict(), work / "recovery.pth")
    write_csv(work / "updates.csv", ("update", *LOSS_FIELDS, "preclip_norm", "path_grad_O", "path_grad_S",
        "logit_rms_O", "logit_rms_C", "logit_rms_S", *GRAD_FIELDS), logs)
    metrics = dict(zip(LOSS_FIELDS, (totals / config["updates"]).tolist()))
    if recovery is None:
        metrics = {name: value for name, value in metrics.items() if not name.startswith("recover_")}
    write_json(work / "run_metadata.json", dict(matched_training=config, architecture=SCFR.ARCHITECTURE, arm=arm,
        checkpoint=(output / saved.name).as_posix(), checkpoint_sha256=sha256_file(saved),
        init_sha256=calibration["init_sha256"], source_sha256=source_hashes(),
        calibration_sha256=calibration["metadata_sha256"], gradient_weight=10., lambda_r=v2.REL_WEIGHT,
        recovery_sha256=None if recovery is None else sha256_file(work / "recovery.pth"),
        auxiliary_weights=weights if recovery is not None else (0., 0.), metrics=metrics, updates=config["updates"],
        samples=len(ids), new_lr=NEW_LR, adamw_betas=v1.BETAS))


def register_training(folder):
    meta_file = folder / "run_metadata.json"
    saved = read_json(meta_file)
    config = saved["matched_training"]
    identifier = f"QXS-E2-SCFR-V1-TRAIN-{saved['arm']}"
    register_many_safely([dict(id=identifier, comparable_group=identifier, dataset="QXS-SAROPT", method=saved["arm"],
        split="train", offset=0, sample_count=saved["samples"], task="training", status="training_complete",
        result_dir=folder.as_posix(), metadata_path=meta_file.as_posix(), checkpoint=saved["checkpoint"],
        checkpoint_sha256=saved["checkpoint_sha256"], parent_checkpoint=config["parent_checkpoint"],
        parent_checkpoint_sha256=config["parent_checkpoint_sha256"], split_manifest=config["split_manifest"],
        split_manifest_sha256=config["split_manifest_sha256"], metric_profile="training_loss", output_policy="float_loss",
        metrics=saved["metrics"], metric_source=dict(type="json_paths", path=meta_file.as_posix(),
                                               paths={key: ["metrics", key] for key in saved["metrics"]}))])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("calibrate", "train", "evaluate"))
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--epochs", type=int, choices=(1,), default=1)
    parser.add_argument("--split", choices=("val200",), default="val200")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--register-only", action="store_true")
    args = parser.parse_args()
    arms = tuple(args.arms.split(","))
    if not arms or len(set(arms)) != len(arms) or not set(arms) <= set(ARMS):
        parser.error(f"Choose distinct arms from {ARMS}")
    if args.output_dir is not None and args.mode != "evaluate":
        parser.error("--output-dir applies to evaluation")
    if args.register_only:
        if args.mode == "evaluate":
            from e2_scfr_evaluation import register
            register(args.output_dir or OUTPUT)
        elif args.mode == "train":
            for arm in arms:
                register_training(ROOT / arm)
        else:
            parser.error("Calibration is recorded in its own manifest")
        return
    device = v1.cuda_device(args.device)
    if args.mode != "evaluate" and not torch.cuda.is_bf16_supported():
        parser.error("Matched calibration and training require CUDA BF16")
    use_fp32()
    if args.mode == "evaluate":
        from e2_scfr_evaluation import evaluate
        evaluate(args.output_dir or OUTPUT, ROOT, arms, device)
        return
    state, config, pairs = matched_inputs(device)
    folder = ROOT / "calibration"
    if args.mode == "calibrate":
        work = begin_run(folder)
        calibrate(work, folder, state, config, pairs, device)
        work.rename(folder)
        return
    meta_file = folder / "run_metadata.json"
    calibration = read_json(meta_file)
    if (calibration["architecture"] != SCFR.ARCHITECTURE or calibration["source_sha256"] != source_hashes()
            or calibration["init_sha256"] != sha256_file(Path(calibration["init"]))
            or calibration["matched_training"] != config):
        raise ValueError("Calibration does not match the current matched SCFR protocol")
    calibration["metadata_sha256"] = sha256_file(meta_file)
    for arm in arms:
        output = ROOT / arm
        if output.exists():
            record = read_json(output / "run_metadata.json")
            if (record["arm"] != arm or record["calibration_sha256"] != calibration["metadata_sha256"]
                    or record["checkpoint_sha256"] != sha256_file(Path(record["checkpoint"]))):
                raise ValueError(f"Existing SCFR checkpoint does not match this run: {arm}")
        else:
            work = begin_run(output)
            run_training(work, output, arm, state, config, pairs, device, calibration)
            work.rename(output)
        register_training(output)


if __name__ == "__main__":
    main()
