"""LWPD-E3-A frozen Stage A, matched val64 scoring, and CUDA integration smoke."""

import argparse
import csv
import random
import time
from collections import defaultdict
from pathlib import Path, WindowsPath

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from cddfuse_lwpd_amp import FP32Losses, fp32_cc
from cddfuse_lwpd_encoder import LWPD_REPLACEMENT_VARIANT
from diagnose_lwpd_e2_gate_causality import compose_rgb_y
from diagnose_lwpd_e2_information_batch2 import BATCH1
from lwpd_e3a import CONFIDENCE_MODES, E3ADetailExchange, SPECS
from lwpd_structure_detail import CONTRASTS as STRUCTURE_CONTRASTS, SPECS as STRUCTURE_SPECS, StructureDetailProbe
from rescore_qxs_test1000_rgb_paper import rgb_y
from run_cddfuse_lwpd_full import FullImageDataset
from run_dcfd_frozen import device_identity, quantize, source_pair
from run_e2_aspr_pilot import summarize
from run_e2_drpr_pilot import register_many_safely
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import pending
from run_qxs_reference_test1000 import DATA, METRICS, read_json, write_json
from test_OS import forward_variant, load_variant_models
from train_OS import seed_everything, sha256_file
from utils.dataset_os import manifest_pairs
from utils.Evaluator import PaperEvaluator


BATCH2 = BATCH1.parent / "train8000_val64_batch2_20261212"
FORMAT = "lwpd_e3a_stage_a_v1"
LOSS = {"stage2_gradient_weight": 10., "decomp_weight": 2.}
LR, CLIP, ACCUM = 1e-4, .01, 8


def source_hashes():
    names = (Path(__file__).name, "lwpd_e3a.py", "lwpd_structure_detail.py", "e2_local_correspondence.py", "cddfuse_lwpd_amp.py",
             "cddfuse_lwpd_encoder.py", "lwpd.py", "net.py", "train_OS.py", "utils/Evaluator.py")
    return {name: sha256_file(Path(__file__).resolve().parent / name) for name in names}


def provenance():
    p = read_json(BATCH1 / "run_metadata.json")
    prior = read_json(BATCH2 / "run_metadata.json")
    checkpoint = p["checkpoints"]["lwpd"]
    train_manifest = Path(p["training_manifest"])
    fixed_manifest = Path(p["split_manifest"])
    full, _ = manifest_pairs(DATA, train_manifest)
    fixed, local = manifest_pairs(DATA, fixed_manifest)
    ids = [optical.stem for optical, _ in fixed["val"]]
    if (len(full["train"]) != 8000 or len(fixed["train"]) != 1024 or len(ids) != 64
        or not set(local["splits"]["train"]) <= {o.stem for o, _ in full["train"]}
        or not set(ids) <= {o.stem for o, _ in full["val"]} or ids != p["scene_ids"] or ids != prior["scene_ids"]
        or sha256_file(train_manifest) != p["training_manifest_sha256"]
        or sha256_file(fixed_manifest) != p["split_manifest_sha256"]
        or sha256_file(Path(checkpoint["checkpoint"])) != checkpoint["checkpoint_sha256"]
        or prior["checkpoint_sha256"] != checkpoint["checkpoint_sha256"]
        or prior["metric_profile"] != "paper" or prior["output_policy"] != "saved_rgb_uint8_then_y"):
        raise ValueError("Expected archived train8000 LWPD-E2, nested train1024 and fixed RGB-paper val64")
    return checkpoint, {"pilot1024": fixed["train"], "full8000": full["train"], "val": fixed["val"]}, ids, p


def backbone(checkpoint, device):
    with torch.serialization.safe_globals([WindowsPath]):
        models, _ = load_variant_models(Path(checkpoint["checkpoint"]), str(device), requested=LWPD_REPLACEMENT_VARIANT)
    for model in models.values():
        model.requires_grad_(False).eval()
    return models


def make_adapter(arm, device):
    return (StructureDetailProbe(arm) if arm in STRUCTURE_SPECS else E3ADetailExchange(arm)).to(device)


def structure_spec(arm):
    spec = STRUCTURE_SPECS.get(arm)
    return dict(zip(("optical_active", "sar_active", "use_base", "use_direction_gate"), spec)) if spec else None


def predict(models, adapter, optical, sar, valid, *, mode="learned", generator=None):
    structural = isinstance(adapter, StructureDetailProbe)
    with torch.no_grad():
        encoder = models["encoder"]
        if structural:
            features = [encoder.encoder_level1(encoder.patch_embed(x)) for x in (optical, sar)]
            (bo, do, bs, ds), info = encoder.lwpd(*features, sar_image=sar, return_diagnostics=True)
        else:
            bo, do, bs, ds = encoder(optical, sar)
        base = models["base_fuse"](bo + bs)
    if structural:
        if mode != "learned":
            raise ValueError("Structure probes have no confidence intervention")
        new_o, new_s, maps = adapter((bo, do, bs, ds), info, valid)
    else:
        new_o, new_s, maps = adapter(do, ds, valid, mode=mode, generator=generator)
    detail = models["detail_fuse"](new_o + new_s)
    fused, _ = models["decoder"](optical, base, detail)
    return fused, (bo, new_o, bs, new_s), (do, ds), maps


def objective(losses, sources, fused, parts):
    optical, sar, mask = sources
    bo, do, bs, ds = parts
    fusion, intensity, gradient = losses.fusion_old(optical, sar, fused, mask, LOSS["stage2_gradient_weight"])
    decomposition = fp32_cc(do, ds).square() / (1.01 + fp32_cc(bo, bs))
    return fusion + LOSS["decomp_weight"] * decomposition, (intensity, gradient, decomposition)


@torch.no_grad()
def diagnostics(parts, old, maps):
    bo, do, bs, ds = parts
    values = {}
    for name, base, detail, source, route in zip(("optical", "sar"), (bo, bs), (do, ds), old, maps):
        support = route["support"]
        confidences = route["confidence"][support] if route["confidence"] is not None else None
        values.update({
            f"{name}_base_rms": base.float().square().mean().sqrt().item(),
            f"{name}_e2_detail_rms": source.float().square().mean().sqrt().item(),
            f"{name}_e3_detail_rms": detail.float().square().mean().sqrt().item(),
            f"{name}_residual_rms": route["residual"].float().square().mean().sqrt().item(),
            f"{name}_lambda": route["strength"].item(),
            f"{name}_match_support_fraction": support.float().mean().item(),
            f"{name}_confidence_mean": confidences.mean().item() if confidences is not None and confidences.numel() else None,
        })
        if confidences is not None and confidences.numel():
            p10, p50, p90 = torch.quantile(confidences, confidences.new_tensor([.1, .5, .9])).tolist()
        else:
            p10 = p50 = p90 = None
        for suffix, value in zip(("p10", "p50", "p90"), (p10, p50, p90)):
            values[f"{name}_confidence_{suffix}"] = value
        if "base_reference" in route:
            valid = route["base_valid"] & support
            ref = route["base_reference"][valid]
            if ref.numel():
                lo, hi = torch.quantile(ref, ref.new_tensor([.33, .67]))
                native = source.float()
                residual = route["residual"].float()
                dot = (native * residual).sum(1, keepdim=True)
                energy = native.square().sum(1, keepdim=True)
                distinct = hi > lo
                for group, mask in (("high", valid & (route["base_reference"] >= hi) & distinct),
                                    ("low", valid & (route["base_reference"] <= lo) & distinct)):
                    denominator = energy[mask].sum().item()
                    values[f"{name}_{group}_base_residual_projection"] = (
                        dot[mask].sum().item() / denominator if denominator > 1e-12 else None)
                    values[f"{name}_{group}_base_pixels"] = int(mask.sum())
            else:
                for group in ("high", "low"):
                    values[f"{name}_{group}_base_residual_projection"] = None
                    values[f"{name}_{group}_base_pixels"] = 0
    return values


def write_rows(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def ledger(output, path, manifest, sample_count, meta, task, *, arm, metrics=None, case=None):
    id_ = f"QXS-LWPD-E3A-{task.upper()}-{output.name}"
    if case is not None:
        id_ += f"-{case}"
    record = dict(
        id=id_, comparable_group=f"QXS-LWPD-E3A-{task.upper()}-{output.name}",
        method=f"LWPD-E3-A {arm}" + (f" {case}" if case else ""),
        task=task, status="training_complete" if task == "training" else "validation_complete",
        dataset="QXS-SAROPT", split="train" if task == "training" else "val", offset=0,
        sample_count=sample_count, split_manifest=manifest.as_posix(), split_manifest_sha256=sha256_file(manifest),
        checkpoint=path.as_posix(), checkpoint_sha256=sha256_file(path), metadata_path=meta.as_posix(),
        result_dir=output.as_posix() if case is None else (output / case).as_posix(),
        raw_metrics=(output / ("history.csv" if case is None else f"{case}/metrics.csv")).as_posix(),
        metrics=metrics or {},
    )
    if case is not None:
        record.update(metric_profile="paper", output_policy="saved_rgb_uint8_then_y",
                      metric_source=dict(type="json_paths", path=(output / "registry_metrics.json").as_posix(),
                                         paths={name: [case, name] for name in metrics}))
    return record


def train(args, parent, splits, device, previous):
    adapter = make_adapter(args.arm, device)
    models = backbone(parent, device)
    losses = FP32Losses().to(device)
    pairs = splits[args.train_set]
    data = FullImageDataset(pairs, patch_size=256, training=True)
    # Shared/asymmetric initializers consume different amounts of torch RNG.
    shuffle_rng = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(data, batch_size=1, shuffle=True, num_workers=0, generator=shuffle_rng)
    optimizer = torch.optim.Adam(adapter.parameters(), lr=LR)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=.5)
    work = pending(args.output_dir)
    train_manifest = work / "train_manifest.json"
    write_json(train_manifest, dict(dataset="QXS-SAROPT", parent_manifest=previous["training_manifest"],
                                  parent_manifest_sha256=previous["training_manifest_sha256"],
                                  splits=dict(train=[o.stem for o, _ in pairs], val=[], test=[])))
    history, updates = [], []
    completed_epochs = 0
    last_complete = None
    stopped = False
    filename = None

    def save_weights(name, epoch, step, complete):
        target = work / name
        temporary = target.with_suffix(".saving")
        torch.save(dict(format=FORMAT, arm=args.arm, epoch=epoch, epoch_step=step, epoch_complete=complete,
                        parent=parent, stage_a=adapter.state_dict(), optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(), scaler=scaler.state_dict()), temporary)
        temporary.replace(target)

    for epoch in range(1, args.epochs + 1):
        if args.deadline_unix is not None and time.time() >= args.deadline_unix:
            stopped = True
            break
        random.seed(args.seed + epoch - 1)
        adapter.train()
        aggregate = defaultdict(list)
        optimizer.zero_grad(set_to_none=True)
        successful, skipped = 0, 0
        for step, (optical, sar, mask, scene_ids) in enumerate(loader, 1):
            inputs = optical.to(device), sar.to(device), mask.to(device)
            with torch.autocast("cuda", dtype=torch.float16):
                fused, parts, old, routes = predict(models, adapter, *inputs)
                loss, components = objective(losses, inputs, fused, parts)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}, image {scene_ids[0]}")
            window_size = min(ACCUM, len(loader) - ((step-1) // ACCUM)*ACCUM)
            scaler.scale(loss / window_size).backward()
            at_update = step % ACCUM == 0 or step == len(loader)
            if at_update:
                scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(adapter.parameters(), CLIP)
                before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                okay = scaler.get_scale() >= before
                successful += int(okay)
                skipped += int(not okay)
                optimizer.zero_grad(set_to_none=True)
                updates.append(dict(epoch=epoch, step=step, image=scene_ids[0], unscaled_grad_norm=norm.item(),
                                    optimizer_step=int(okay), loss=loss.item(), **diagnostics(parts, old, routes)))
            aggregate["loss"].append(loss.item())
            for name, value in zip(("intensity", "gradient", "decomp"), components):
                aggregate[name].append(value.item())
            if step == 1 or step % 64 == 0 or step == len(loader):
                print(f"epoch {epoch}  {step}/{len(loader)}  loss={loss.item():.5f}", flush=True)
            if at_update:
                if args.checkpoint_every_updates and successful and okay and successful % args.checkpoint_every_updates == 0:
                    save_weights("latest_budget.pth", epoch, step, step == len(loader))
                if args.deadline_unix is not None and time.time() >= args.deadline_unix:
                    stopped = True
                    break
        if not successful:
            if stopped and last_complete:
                print("Budget expired before a successful new update; retaining the last complete epoch.", flush=True)
                break
            raise RuntimeError("All optimizer updates in the epoch were skipped")
        row = {name: float(np.mean(values)) for name, values in aggregate.items()}
        complete = step == len(loader)
        history.append(dict(epoch=epoch, samples_seen=step, epoch_complete=int(complete),
                            successful_updates=successful, skipped_updates=skipped, **row))
        if complete:
            completed_epochs += 1
            scheduler.step()
            for group in optimizer.param_groups:
                group["lr"] = max(group["lr"], 1e-6)
            filename = last_complete = f"epoch_{epoch:03d}.pth"
        else:
            filename = f"epoch_{epoch:03d}_partial.pth"
        save_weights(filename, epoch, step, complete)
        write_rows(work / "history.csv", history)
        write_rows(work / "updates.csv", updates)
        if stopped:
            print(f"Time budget reached at safe accumulation boundary: epoch {epoch}, {step}/{len(loader)}", flush=True)
            break
    if filename is None:
        raise RuntimeError("The budget expired before any optimizer update; no trained checkpoint was published")
    write_json(work / "run_metadata.json", dict(
        format=FORMAT, arm=args.arm, structure_spec=structure_spec(args.arm), parent=parent,
        frozen=list(models), train_set=args.train_set, train_pairs=len(pairs),
        epochs=args.epochs, completed_epochs=completed_epochs, budget_stop=stopped,
        last_complete_checkpoint=last_complete, final_epoch_samples_seen=history[-1]["samples_seen"],
        seed=args.seed, shuffle_seed=args.seed, augmentation_epoch_seed="seed + epoch - 1",
        loss=LOSS, lr=LR, gradient_clip=CLIP, accumulation_steps=ACCUM,
        training_list_sha256=sha256_file(train_manifest), training_manifest=previous["training_manifest"],
        training_manifest_sha256=previous["training_manifest_sha256"], dtype="fp16_amp_fp32_matching_and_loss",
        device=device_identity(device), checkpoint=filename, checkpoint_sha256=sha256_file(work / filename),
        source_sha256=source_hashes(),
    ))
    work.rename(args.output_dir)
    if last_complete:
        register_many_safely([ledger(args.output_dir, args.output_dir / last_complete, args.output_dir / train_manifest.name,
                                    len(pairs), args.output_dir / "run_metadata.json", "training", arm=args.arm)])
    print(args.output_dir / filename)


def archived_baseline(ids):
    path = BATCH2 / "counterfactual_metrics.csv"
    with path.open(newline="", encoding="utf-8") as f:
        rows = {r["scene_id"]: tuple(float(r[k]) if r[k] else np.nan for k in METRICS)
                for r in csv.DictReader(f) if r["case"] == "E0"}
    if list(rows) != ids:
        raise ValueError("Expected the existing formal E2 RGB-paper E0 scores in val64 order")
    return path, [(rows[scene], (), ()) for scene in ids]


@torch.inference_mode()
def evaluate(args, parent, pairs, ids, device, previous):
    models = backbone(parent, device)
    base_path, scores = archived_baseline(ids)
    cases = {}
    for ckpt in args.checkpoint:
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        if state["format"] != FORMAT or state["parent"] != parent:
            raise ValueError(f"Expected Stage A weights from the archived E2 parent: {ckpt}")
        arm = state["arm"]
        adapter = make_adapter(arm, device).eval()
        adapter.load_state_dict(state["stage_a"], strict=True)
        modes = CONFIDENCE_MODES if args.confidence_all and arm in SPECS and SPECS[arm][1] != "none" else ("learned",)
        for mode in modes:
            name = f"{arm}_{mode}"
            if name in cases:
                raise ValueError(f"Provide only one checkpoint per model arm: {arm}")
            cases[name] = adapter, mode, ckpt
    work = pending(args.output_dir)
    results = {"e2": scores, **{name: [] for name in cases}}
    extra = []
    (work / "e2").mkdir()
    for name in cases:
        (work / name / "rgb").mkdir(parents=True)
    for index, (scene, pair) in enumerate(zip(ids, pairs), 1):
        _, sar_u8, optical_ycrcb, (optical, sar) = source_pair(pair, device)
        for name, (adapter, mode, _) in cases.items():
            rng = torch.Generator(device=device).manual_seed(args.seed + int(scene))
            fused, parts, old, maps = predict(models, adapter, optical, sar, sar > 0, mode=mode, generator=rng)
            bgr, _ = compose_rgb_y(quantize(fused), optical_ycrcb)
            rgb_path = work / name / "rgb" / f"{scene}.png"
            Image.fromarray(bgr[:, :, ::-1]).save(rgb_path)
            vec = PaperEvaluator.metric_vector(rgb_y(rgb_path), optical_ycrcb[:, :, 0], sar_u8)
            if mode == "zero":
                np.testing.assert_allclose(vec, scores[index-1][0], atol=1e-10, rtol=0, equal_nan=True)
            results[name].append((vec, (), ()))
            extra.append(dict(scene_id=scene, case=name, **diagnostics(parts, old, maps)))
        if index == 1 or index % 8 == 0 or index == len(ids):
            print(f"val64 {index}/{len(ids)}", flush=True)
    contrasts = [("e2", case) for case in cases]
    for case in cases:
        if not case.endswith("_learned"):
            contrasts.append((case, case.rsplit("_", 1)[0] + "_learned"))
    for before, after in (("e3-1", "e3-2"), ("e3-2", "e3-3"), ("match-only", "e3-3"),
                          ("cycle-only", "e3-3"), *STRUCTURE_CONTRASTS):
        if f"{before}_learned" in cases and f"{after}_learned" in cases:
            contrasts.append((f"{before}_learned", f"{after}_learned"))
    means = summarize(work, ids, results, contrasts, diagnostic_fields=(), source_metrics=())
    write_json(work / "registry_metrics.json", means)
    write_rows(work / "feature_diagnostics.csv", extra)
    write_json(work / "run_metadata.json", dict(
        format=FORMAT, parent=parent, scene_ids=ids, split_manifest=previous["split_manifest"],
        split_manifest_sha256=previous["split_manifest_sha256"], metric_profile="paper",
        output_policy="saved_rgb_uint8_then_y", baseline_csv=base_path.as_posix(),
        baseline_csv_sha256=sha256_file(base_path), device=device_identity(device),
        source_sha256=source_hashes(),
        cases={name: dict(arm=adapter.arm, structure_spec=structure_spec(adapter.arm), confidence=mode, checkpoint=path.as_posix(),
                          checkpoint_sha256=sha256_file(path)) for name, (adapter, mode, path) in cases.items()},
    ))
    work.rename(args.output_dir)
    manifest = Path(previous["split_manifest"])
    entries = [ledger(args.output_dir, path, manifest, len(ids), args.output_dir / "run_metadata.json",
                      "diagnostic", arm=adapter.arm, metrics=means[name], case=name)
               for name, (adapter, _, path) in cases.items()]
    entries.append(ledger(args.output_dir, Path(parent["checkpoint"]), manifest, len(ids),
                          args.output_dir / "run_metadata.json", "diagnostic", arm="E2", metrics=means["e2"], case="e2"))
    register_many_safely(entries)
    print(args.output_dir)


def structure_smoke(parent, pair, device):
    models = backbone(parent, device)
    _, _, _, (optical, sar) = source_pair(pair, device)
    valid = sar > 0
    with torch.no_grad():
        expected, _ = forward_variant(models, LWPD_REPLACEMENT_VARIANT, optical, sar)
    for arm in STRUCTURE_SPECS:
        seed_everything(42)
        adapter = make_adapter(arm, device)
        with torch.no_grad():
            initial, parts, old, _ = predict(models, adapter, optical, sar, valid)
            torch.testing.assert_close(initial, expected, rtol=0, atol=0)
            for detail, original in zip(parts[1::2], old):
                torch.testing.assert_close(detail, original, rtol=0, atol=0)
            for head in adapter.heads.values():
                head[-1].bias.fill_(.01)
            _, changed, old, routes = predict(models, adapter, optical, sar, valid)
            for enabled, detail, previous, route in zip(adapter.active, changed[1::2], old, routes):
                assert bool((detail != previous).any()) == enabled
                assert torch.isfinite(route["base_reference"]).all()
        print(f"{arm}: exact E2 initialization and intended modality isolation verified.")
    seed_everything(42)
    adapter = make_adapter("bg-joint", device)
    with torch.autocast("cuda", dtype=torch.float16):
        fused, parts, _, _ = predict(models, adapter, optical, sar, valid)
        loss, _ = objective(FP32Losses().to(device), (optical, sar, valid.float()), fused, parts)
    loss.backward()
    for head in adapter.heads.values():
        grad = head[-1].weight.grad
        assert grad is not None and grad.isfinite().all() and grad.abs().sum() > 0
    assert all(parameter.grad is None for model in models.values() for parameter in model.parameters())
    print("Joint probe: finite CUDA AMP gradients in both residual heads; frozen network has no gradients.")


def smoke(parent, pair, device, arm):
    if arm in STRUCTURE_SPECS:
        structure_smoke(parent, pair, device)
        return
    models = backbone(parent, device)
    _, _, _, (optical, sar) = source_pair(pair, device)
    with torch.no_grad():
        expected, _ = forward_variant(models, LWPD_REPLACEMENT_VARIANT, optical, sar)
    adapter = E3ADetailExchange().to(device)
    with torch.no_grad():
        initial, parts, old, _ = predict(models, adapter, optical, sar, sar > 0)
        torch.testing.assert_close(initial, expected, rtol=0, atol=0)
        torch.testing.assert_close(parts[1], old[0], rtol=0, atol=0)
        torch.testing.assert_close(parts[3], old[1], rtol=0, atol=0)
        for direction in adapter.directions:
            direction.residual[-1].weight.fill_(1e-4)
        off, _, _, _ = predict(models, adapter, optical, sar, sar > 0, mode="zero")
        torch.testing.assert_close(off, expected, rtol=0, atol=0)
    valid = sar > 0
    fused, parts, _, _ = predict(models, adapter, optical, sar, valid)
    loss, _ = objective(FP32Losses().to(device), (optical, sar, valid.float()), fused, parts)
    loss.backward()
    for direction in adapter.directions:
        for tensor in (direction.q.weight, direction.k.weight, direction.confidence_weight,
                       direction.residual[-1].weight):
            if tensor.grad is None or not tensor.grad.isfinite().all() or not tensor.grad.abs().sum() > 0:
                raise AssertionError("Expected a finite nonzero gradient after opening the synthetic residual head")
    assert all(parameter.grad is None for model in models.values() for parameter in model.parameters())
    print("CUDA smoke: exact E2 zero-init/R=0 identity; bidirectional match, confidence and loss gradients verified.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "eval", "smoke"))
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    parser.add_argument("--metric-profile", choices=["paper"], default="paper")
    parser.add_argument("--arm", choices=(*SPECS, *STRUCTURE_SPECS), default="e3-3")
    parser.add_argument("--train-set", choices=("pilot1024", "full8000"), default="pilot1024")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path, action="append")
    parser.add_argument("--confidence-all", action="store_true")
    parser.add_argument("--deadline-unix", type=float, help="Stop training at the first accumulation boundary after this Unix time")
    parser.add_argument("--checkpoint-every-updates", type=int, default=0,
                        help="Atomically refresh latest_budget.pth every N successful updates")
    args = parser.parse_args()
    if args.epochs < 1 or (args.stage != "smoke" and args.output_dir is None):
        parser.error("Use a positive epoch count and a new --output-dir for train/eval")
    if args.checkpoint_every_updates < 0 or (args.stage != "train" and
                                            (args.deadline_unix is not None or args.checkpoint_every_updates)):
        parser.error("Deadline and periodic checkpointing are training options")
    if args.stage == "eval" and not args.checkpoint:
        parser.error("eval requires at least one --checkpoint")
    seed_everything(args.seed)
    device = cuda_device(args.device)
    parent, splits, ids, previous = provenance()
    if args.stage == "train":
        train(args, parent, splits, device, previous)
    elif args.stage == "eval":
        evaluate(args, parent, splits["val"], ids, device, previous)
    else:
        smoke(parent, splits["val"][0], device, args.arm)


if __name__ == "__main__":
    main()
