"""Matched val200 pilot for gradient-source ownership on Optical Base LWPD-E2."""

import argparse
import csv
import hashlib
from pathlib import Path, WindowsPath
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

import train_lwpd as trainer
from e2_base_anchor import OpticalBaseAnchoredE2
from e2_frozen_mechanism_inputs import DATA, MANIFEST, cached_report, inputs, lock, publish
from e2_frozen_source_gradients import group_statistics, groups, objective_from_checkpoint
from run_dcfd_frozen import device_identity, quantize
from run_e2_aspr_pilot import summarize, write_csv
from run_e2_drpr_pilot import register_many_safely
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import pending
from run_qxs_reference_test1000 import read_json, write_json
from train_direct_fusion import DirectFusionLosses, sha256_file
from utils.dataset_os import OpticalSARDataset, manifest_pairs
from utils.fusion_metrics import FusionEvaluator


SEED, UPDATES = 42, 128
P3B = Path("test_result/e2_frozen_lmdm_d3r_v2/p3-b_val200/run_metadata.json")
PARENT = "FrozenE2"
CONTROL = "Max"
ARMS = (CONTROL, "Balanced", "BoundedSAR")
STRUCTURE = ("CC", "SCD", "SSIM", "MS_SSIM", "PSNR")
GUARDS = {"Nabf": -1, "FMI": 1, "VIF": 1, "Qabf": 1, "MI": 1}
SOURCES = (
    "run_e2_gradient_ownership.py", "e2_frozen_mechanism_inputs.py", "e2_frozen_source_gradients.py",
    "e2_base_anchor.py", "train_lwpd.py", "train_direct_fusion.py", "direct_fusion.py", "net.py", "lwpd.py",
    "utils/loss.py", "utils/dataset_os.py", "run_dcfd_frozen.py", "run_e2_aspr_pilot.py",
    "utils/fusion_metrics.py", "utils/reference_metrics.py", "utils/Evaluator.py",
)


class OwnershipLoss(DirectFusionLosses):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"Unsupported gradient ownership: {arm}")
        self.arm = arm

    def sar_weight(self, optical, sar, valid):
        sar_wins = (sar > optical).float() + 0.5 * (sar == optical).float()
        if self.arm == "Balanced":
            weight = torch.full_like(sar_wins, 0.5)
        elif self.arm == "BoundedSAR":
            weight = sar_wins.clamp(max=0.75)
        else:
            weight = sar_wins
        return torch.where(valid > 0.5, weight, 0.0)

    def fusion(self, optical, sar, fused, valid, gradient_weight):
        if self.arm == CONTROL:
            return super().fusion(optical, sar, fused, valid, gradient_weight)
        with torch.autocast(fused.device.type, enabled=False):
            optical, sar, fused = optical.float(), sar.float(), fused.float()
            target = torch.where(valid > .5, torch.maximum(optical, sar), optical)
            intensity = F.l1_loss(fused, target)
            go, gs = self.sobel(optical), self.sobel(sar)
            measured = self.sobel(fused)
            ws = self.sar_weight(go, gs, valid)
            gradient = ((1 - ws) * (measured - go).abs() + ws * (measured - gs).abs()).mean()
        return intensity + gradient_weight * gradient, intensity, gradient


def load(path):
    with torch.serialization.safe_globals([WindowsPath]):
        return torch.load(path, map_location="cpu", weights_only=True)


def make_model(state, device):
    model = OpticalBaseAnchoredE2()
    model.load_state_dict(state["model"], strict=True)
    return model.to(device)


def setup_training(state, device):
    trainer.set_seed(SEED)
    model = make_model(state, device)
    args = SimpleNamespace(**state["args"])
    optimizer = trainer.make_optimizer(model, args)
    trainer.configure_stage(model, optimizer, "joint", args)
    saved_rates = {group["group_name"]: group["lr"] for group in state["optimizer"]["param_groups"]}
    if {group["group_name"] for group in optimizer.param_groups} != saved_rates.keys():
        raise ValueError("Unexpected E2 optimizer groups")
    for group in optimizer.param_groups:
        group["lr"] = saved_rates[group["group_name"]]
    return model.train(), optimizer, args


def training_pairs(config):
    pool = manifest_pairs(DATA, MANIFEST)[0]["train"]
    count = UPDATES * config["batch_size"] * config["accumulation_steps"]
    indices = torch.randperm(len(pool), generator=torch.Generator().manual_seed(SEED)).tolist()[:count]
    if len(indices) != count:
        raise ValueError("The short pilot exceeds the training split")
    return [pool[i] for i in indices]


def train_arm(folder, arm, state, pairs, device, protocol):
    record = dict(protocol, arm=arm, stage="train")
    ids = [pair[0].stem for pair in pairs]
    checkpoint = folder / "checkpoint.pth"
    if cached_report(folder, record):
        return checkpoint
    model, optimizer, args = setup_training(state, device)
    criterion = OwnershipLoss(arm).to(device)
    dataset = OpticalSARDataset(pairs, training=True, **protocol["patch"])
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)
    fields = ("loss", "intensity", "gradient", "reconstruction", "sar_gradient_ownership")
    totals = np.zeros(len(fields))
    seen, rows = [], []
    exposure = hashlib.sha256()
    parameters = [p for group in optimizer.param_groups for p in group["params"] if p.requires_grad]
    optimizer.zero_grad(set_to_none=True)
    for i, (optical, sar, valid, scenes) in enumerate(loader, 1):
        seen.extend(scenes)
        for tensor in (optical, sar, valid):
            exposure.update(memoryview(tensor.contiguous().numpy()).cast("B"))
        optical, sar, valid = (x.to(device, non_blocking=True) for x in (optical, sar, valid))
        with torch.autocast(device.type, dtype=torch.bfloat16):
            loss, components = trainer.forward_losses(model, criterion, optical, sar, valid, args)
        with torch.no_grad():
            ws = criterion.sar_weight(criterion.sobel(optical.float()), criterion.sobel(sar.float()), valid)
            ownership = float(ws.sum() / (valid > 0.5).sum().clamp_min(1))
        values = np.asarray([float(loss.detach()), *(float(components[k].detach()) for k in fields[1:-1]), ownership])
        if not np.isfinite(values).all():
            raise FloatingPointError(f"{arm}: non-finite loss at microbatch {i}")
        totals += values
        (loss / args.accumulation_steps).backward()
        if i % args.accumulation_steps == 0:
            norm = torch.nn.utils.clip_grad_norm_(parameters, args.clip_grad, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step = i // args.accumulation_steps
            if step == 1 or step % 16 == 0:
                rows.append((step, *values, float(norm)))
                print(f"{arm}: {step}/{UPDATES} updates", flush=True)
    if seen != ids or i != UPDATES * args.accumulation_steps or not all(p.isfinite().all() for p in parameters):
        raise RuntimeError(f"{arm}: training did not reach its fixed budget")
    work = pending(folder)
    torch.save(dict(model=model.state_dict(), arm=arm, updates=UPDATES), work / checkpoint.name)
    write_csv(work / "trace.csv", ("update", *fields, "preclip_norm"), rows)
    digest = sha256_file(work / checkpoint.name)
    record.update(checkpoint=checkpoint.as_posix(), checkpoint_sha256=digest,
                  training_metrics=dict(zip(fields, (totals / i).tolist())),
                  augmented_input_sha256=exposure.hexdigest())
    publish(folder, work, record, SOURCES, ids)
    return checkpoint


@torch.inference_mode()
def evaluate(state, checkpoints, ids, pairs, device):
    results = {}
    states = {PARENT: state, **{arm: load(path) for arm, path in checkpoints.items()}}
    for arm, saved in states.items():
        model = make_model(saved, device).eval()
        results[arm] = []
        for i, pair in enumerate(pairs, 1):
            o, s, _, o8, s8 = inputs(pair, device)
            # The geometric mask is used in probes; the primary image score uses the full image.
            fused = quantize(model(o, s))
            results[arm].append((FusionEvaluator.metric_vector(fused, o8, s8), (), ()))
            if i == 1 or i % 50 == 0 or i == len(ids):
                print(f"{arm}: val {i}/{len(ids)}", flush=True)
    return results


def mechanism_rows(model, pairs, device, objective, *, crop=None):
    """Repeat the P3-B weighted-gradient attribution on the same frozen parent."""
    modules = groups(model)
    parameters = [p for module in modules.values() for p in module]
    criteria = {arm: OwnershipLoss(arm).to(device) for arm in ARMS}
    original = criteria[CONTROL]
    for pair in pairs:
        optical, sar, *_ = inputs(pair, device)
        if crop is not None:
            optical, sar = (x[..., :crop, :crop].contiguous() for x in (optical, sar))
        valid = sar > objective["sar_invalid_threshold"]
        with torch.no_grad():
            encoded = model.encode_pair(optical, sar)
            go, gs = original.sobel(optical), original.sobel(sar)
        fused = model.reconstruct(optical, *model.fuse_features(*encoded))
        measured = original.sobel(fused)
        for arm, criterion in criteria.items():
            ws = criterion.sar_weight(go, gs, valid)
            left = objective["gradient_weight"] * ((1 - ws) * (measured - go).abs()).mean()
            right = objective["gradient_weight"] * (ws * (measured - gs).abs()).mean()
            g_opt = torch.autograd.grad(left, parameters, retain_graph=True, allow_unused=True)
            g_sar = torch.autograd.grad(right, parameters, retain_graph=arm != ARMS[-1], allow_unused=True)
            offset = 0
            for name, module in modules.items():
                stop = offset + len(module)
                stats = group_statistics(g_opt[offset:stop], g_sar[offset:stop])
                yield pair[0].stem, arm, name, *stats
                offset = stop


def screen(path):
    paired = {}
    with path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            if row["control"] not in (CONTROL, PARENT) or row["candidate"] in (CONTROL, PARENT):
                continue
            paired.setdefault((row["control"], row["candidate"]), {})[row["metric"]] = row
    outcome = {}
    for arm in ARMS[1:]:
        comparisons = {}
        for reference in (CONTROL, PARENT):
            rows = paired[reference, arm]
            gains = {m: float(rows[m]["candidate_minus_control"]) for m in STRUCTURE if rows[m]["ci_low"]}
            confirmed = [m for m in gains if float(rows[m]["ci_low"]) > 0]
            deteriorations = [
                m for m, direction in GUARDS.items()
                if rows[m]["ci_low"] and direction * float(rows[m]["ci_high" if direction > 0 else "ci_low"]) < 0
            ]
            passed = (
                len(gains) == len(STRUCTURE) and all(v > 0 for v in gains.values()) and len(confirmed) >= 2
                and all(rows[m]["ci_low"] for m in GUARDS) and not deteriorations
            )
            comparisons[reference] = dict(passed=passed, structure_deltas=gains, confirmed_gains=confirmed,
                                          guard_deteriorations=deteriorations,
                                          common_counts={m: int(rows[m]["common_count"]) for m in (*STRUCTURE, *GUARDS)})
        outcome[arm] = dict(passed=all(r["passed"] for r in comparisons.values()), comparisons=comparisons)
    return outcome


def register(destination, metadata):
    tag = hashlib.sha256(destination.as_posix().encode()).hexdigest()[:12]
    group = f"QXS-E2-GRADIENT-OWNERSHIP-PILOT-V1-{tag}"
    entries = []
    for arm in (PARENT, *ARMS):
        checkpoint = metadata["evaluation_checkpoints"][arm]
        folder = destination / arm
        raw = (folder / "metrics.csv").as_posix()
        metrics = metadata["metrics"][arm]
        entries.append(dict(
            id=f"{group}-{arm}", comparable_group=group, method=arm, dataset="QXS-SAROPT", task="validation",
            status="validation_complete", split="val", offset=0, sample_count=len(metadata["scene_ids"]),
            selected_scene_ids=metadata["scene_ids"], checkpoint=checkpoint["path"], checkpoint_sha256=checkpoint["sha256"],
            split_manifest=metadata["split_manifest"], split_manifest_sha256=metadata["split_manifest_sha256"],
            metric_profile=metadata["metric_profile"], output_policy=metadata["output_policy"], metrics=metrics,
            result_dir=folder.as_posix(), metadata_path=(destination / "run_metadata.json").as_posix(),
            raw_metrics=raw, metric_source=dict(type="csv_row", path=raw, match={"image": "mean"},
                                               columns={k: k for k in metrics}),
        ))
        if arm == PARENT:
            continue
        record = read_json(Path(checkpoint["path"]).parent / "run_metadata.json")
        train_folder = Path(checkpoint["path"]).parent
        source = (train_folder / "run_metadata.json").as_posix()
        values = record["training_metrics"]
        entries.append(dict(
            id=f"{group}-TRAIN-{arm}", comparable_group=f"{group}-TRAIN-{arm}", method=arm, dataset="QXS-SAROPT",
            task="training", status="training_complete", split="train", offset=0, sample_count=len(record["scene_ids"]),
            checkpoint=checkpoint["path"], checkpoint_sha256=checkpoint["sha256"],
            split_manifest=metadata["train_manifest"], split_manifest_sha256=metadata["train_manifest_sha256"],
            parent_checkpoint=metadata["checkpoint"], parent_checkpoint_sha256=metadata["checkpoint_sha256"],
            metric_profile="training_loss", output_policy="float_loss", metrics=values,
            result_dir=train_folder.as_posix(), metadata_path=source, raw_metrics=(train_folder / "trace.csv").as_posix(),
            metric_source=dict(type="json_paths", path=source, paths={k: ["training_metrics", k] for k in values}),
        ))
    register_many_safely(entries)


def smoke(state, pair, device):
    model, _, args = setup_training(state, device)
    o, s, _, o8, s8 = inputs(pair, device)
    with torch.no_grad():
        assert len(FusionEvaluator.metric_vector(quantize(model(o, s)), o8, s8)) == 14
    o, s = (x[..., :96, :96].contiguous() for x in (o, s))
    valid = (s > args.invalid_threshold).float()
    for arm in ARMS:
        model.zero_grad(set_to_none=True)
        criterion = OwnershipLoss(arm).to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            loss, components = trainer.forward_losses(model, criterion, o, s, valid, args)
            if arm == CONTROL:
                with torch.no_grad():
                    original, _ = trainer.forward_losses(model, DirectFusionLosses().to(device), o, s, valid, args)
                torch.testing.assert_close(loss, original, rtol=0, atol=0)
        loss.backward()
        assert all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())
        print(f"{pair[0].stem}/{arm}: loss={float(loss.detach()):.6f} gradient={float(components['gradient'].detach()):.6f}",
              flush=True)
    rows = list(mechanism_rows(model.eval(), [pair], device, dict(
        gradient_weight=args.gradient_weight, sar_invalid_threshold=args.invalid_threshold
    ), crop=96))
    assert len(rows) == len(ARMS) * 5
    print("Single-scene attribution passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--output-root", type=Path, default=Path("test_result/e2_gradient_ownership_v1"))
    parser.add_argument("--smoke", action="store_true", help="Use one val image and backward only")
    args = parser.parse_args()
    device = cuda_device(args.device)
    ids, pairs, record = lock("val200")
    objective = objective_from_checkpoint(record)
    p3b = read_json(P3B)
    if any(record[key] != p3b[key] for key in ("checkpoint_sha256", "split_manifest_sha256")) or objective != p3b["original_objective"]:
        raise ValueError("The checkpoint, cohort, or objective differs from P3-B")
    state = load(record["checkpoint"])
    if args.smoke:
        smoke(state, pairs[0], device)
        return
    config = state["args"]
    train = training_pairs(config)
    protocol = dict(
        record, precision="bf16_forward_fp32_loss", optimizer="fresh_adamw_historical_lr",
        train_manifest=MANIFEST.as_posix(), train_manifest_sha256=sha256_file(MANIFEST),
        seed=SEED, updates=UPDATES, device=device_identity(device), objective=objective,
        p3b_metadata=P3B.as_posix(), p3b_metadata_sha256=sha256_file(P3B),
        batch_size=config["batch_size"], accumulation_steps=config["accumulation_steps"],
        patch={k: config[k] for k in ("patch_size", "min_valid_fraction", "invalid_threshold")},
        training_order_sha256=hashlib.sha256("\n".join(p[0].stem for p in train).encode()).hexdigest(),
        sources_sha256={path: sha256_file(Path(path)) for path in SOURCES},
    )
    destination = args.output_root / "val200"
    expected = dict(protocol, stage="val200")
    if cached_report(destination, expected):
        register(destination, read_json(destination / "run_metadata.json"))
        return
    checkpoints = {arm: train_arm(args.output_root / "training" / arm, arm, state, train, device, protocol) for arm in ARMS}
    exposures = {read_json(path.parent / "run_metadata.json")["augmented_input_sha256"] for path in checkpoints.values()}
    if len(exposures) != 1:
        raise RuntimeError("The three arms received different input data or augmentations")
    results = evaluate(state, checkpoints, ids, pairs, device)
    work = pending(destination)
    for arm in results:
        (work / arm).mkdir()
    contrasts = [(PARENT, arm) for arm in ARMS] + [(CONTROL, arm) for arm in ARMS[1:]]
    metrics = summarize(work, ids, results, contrasts, diagnostic_fields=(), source_metrics=())
    subset = [pairs[i] for i in np.linspace(0, len(pairs) - 1, 16, dtype=int)]
    attribution_model = make_model(state, device).eval()
    fields = ("scene", "arm", "group", "optical_norm", "sar_norm", "cosine", "sar_to_optical_norm")
    gradients = list(mechanism_rows(attribution_model, subset, device, objective))
    write_csv(work / "source_gradients.csv", fields, gradients)
    slices = {(row[1], row[2]): [] for row in gradients}
    for _, arm, group, _, _, _, ratio in gradients:
        if ratio is not None:
            slices[arm, group].append(ratio)
    write_csv(work / "source_gradient_summary.csv", ("arm", "group", "count", "median_sar_to_optical_norm"),
              ((arm, group, len(values), np.median(values) if values else None)
               for (arm, group), values in slices.items()))
    decision = screen(work / "paired_comparison.csv")
    write_json(work / "decision.json", decision)
    paths = {PARENT: Path(record["checkpoint"]), **checkpoints}
    expected.update(metrics=metrics, gradient_attribution_scene_ids=[pair[0].stem for pair in subset],
                    evaluation_checkpoints={
        arm: dict(path=path.as_posix(), sha256=sha256_file(path)) for arm, path in paths.items()
    })
    publish(destination, work, expected, SOURCES, ids)
    register(destination, read_json(destination / "run_metadata.json"))
    print(decision, flush=True)


if __name__ == "__main__":
    main()
