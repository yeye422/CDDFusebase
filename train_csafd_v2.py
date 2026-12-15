"""Matched CSAFD V2 A1/A2/A3 training and validation screens."""

import argparse
import csv
import hashlib
import json
import math
import random
import shutil
from statistics import fmean
from pathlib import Path, WindowsPath

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from csafd_v2 import ARMS, V2ScreenModel
from train_csafd_a2 import (
    ACCUMULATION_STEPS, B0, DATA, FP32Losses, SEED, STAGE_EPOCHS,
    OpticalSARDataset, manifest_pairs, seed_everything, sha256_file,
    stage1_loss, train_epoch, validate_fusion, validate_reconstruction, write_json,
)


DIRECTIONS = dict.fromkeys(("FMI", "VIF", "MI", "SCD", "Qabf", "SSIM", "MS_SSIM"), 1)
DIRECTIONS["Nabf"] = -1
SKIP_DROP = 0.25
FIDELITY_WEIGHT = 0.05
SCRATCH_PRESET = "scratch2000-4x12"
SCRATCH_FULL_PRESET = "scratch8000-4x12"
SCRATCH_EPOCHS = {1: 4, 2: 12}
SCRATCH_LR = 1e-4
WARM_JOINT_LR = {1: {"new": 2e-4, "pretrained": 5e-5},
                 2: {"new": 1e-4, "pretrained": 5e-5}}


def set_stage_mode(model, stage, from_scratch=False, *, warm_joint=False):
    model.train(from_scratch or stage == 2)
    model.decomposition.train()
    if warm_joint and stage == 1:
        model.shared_encoder.train()
        model.decoder.train()


def optimizer_for(model, stage, from_scratch=False, *, warm_joint=False):
    set_stage_mode(model, stage, from_scratch, warm_joint=warm_joint)
    if warm_joint:
        model.requires_grad_(stage == 2)
        rates = WARM_JOINT_LR[stage]
        groups = []
        modules = [(model.shared_encoder, "pretrained"), (model.decoder, "pretrained"),
                   (model.decomposition, "pretrained" if model.arm == "A1" else "new")]
        if stage == 2:
            modules.extend(((model.base_fusion, "pretrained"), (model.detail_fusion, "pretrained")))
            if model.arm == "A3":
                modules.append((model.fusion_routes, "new"))
        for module, kind in modules:
            module.requires_grad_(True)
            groups.append({"params": module.parameters(), "lr": rates[kind]})
        return torch.optim.Adam(groups, weight_decay=0)
    if from_scratch:
        model.requires_grad_(True)
        # Only encoder, decomposition and reconstruction decoder participate in stage 1.
        modules = (model.shared_encoder, model.decomposition, model.decoder)
        parameters = (p for module in modules for p in module.parameters())
        return torch.optim.Adam(model.parameters() if stage == 2 else parameters,
                                lr=SCRATCH_LR, weight_decay=0)
    model.requires_grad_(stage == 2)
    model.decomposition.requires_grad_(True)
    head = list(model.decomposition.parameters())
    if stage == 2 and model.arm == "A3":
        head.extend(model.fusion_routes.parameters())
    groups = [{"params": head, "lr": 5e-5 if stage == 1 else 1e-5}]
    if stage == 2:
        for module in (model.shared_encoder, model.base_fusion, model.detail_fusion, model.decoder):
            groups.append({"params": module.parameters(), "lr": 1e-6})
    return torch.optim.Adam(groups, weight_decay=0)


def training_objective(model, losses, stage, skip_rng):
    def objective(optical, sar, mask):
        with torch.autocast("cuda", dtype=torch.float16, enabled=optical.is_cuda):
            if stage == 2:
                fused = model(optical, sar, mask)
            else:
                (bo, do, bs, ds), (xo, xs), _ = model.decompose_pair(optical, sar, mask)
                drop_o, drop_s = torch.rand(2, generator=skip_rng).tolist()
                oh = model.reconstruct(optical if drop_o >= SKIP_DROP else None, bo, do)
                sh = model.reconstruct(sar if drop_s >= SKIP_DROP else None, bs, ds)
        if stage == 2:
            return losses.fusion_old(optical, sar, fused, mask, 10)[0]
        optical_error = F.smooth_l1_loss(bo.float() + do.float(), xo.detach().float(), reduction="mean")
        sar_error = F.smooth_l1_loss(bs.float() + ds.float(), xs.detach().float(), reduction="none")
        sar_error = (sar_error * mask).sum() / (mask.sum() * xs.shape[1]).clamp_min(1)
        return stage1_loss(losses, optical, sar, mask, oh, sh) + FIDELITY_WEIGHT * (optical_error + sar_error)
    return objective


def dominates(first, second):
    delta = [sign * (first[name] - second[name]) for name, sign in DIRECTIONS.items()]
    return min(delta) >= 0 and max(delta) > 0


def screen_pass(scores, reference):
    targets = {"FMI": 1.02, "VIF": 1.02, "MI": .995, "SCD": .995, "Qabf": 1.,
               "SSIM": .995, "MS_SSIM": .995}
    return all(scores[key] >= reference[key] * value for key, value in targets.items()) and (
        scores["Nabf"] <= reference["Nabf"] * .90
    )


def choose_epoch(candidates, reference):
    frontier = [x for x in candidates if not any(dominates(y["scores"], x["scores"]) for y in candidates)]
    passing = [x for x in frontier if reference and screen_pass(x["scores"], reference)]
    # Equal ordinal weights on the eight metrics. Stable tie break uses earlier epoch.
    def rank(x):
        return sum(
            sign * (y["scores"][name] - x["scores"][name]) > 0
            for name, sign in DIRECTIONS.items() for y in candidates
        ), x["epoch"]
    chosen = min(passing or frontier, key=rank)
    return {"screen_pass": bool(passing) if reference else None, "selected_epoch": chosen["epoch"],
            "scores": chosen["scores"], "pareto_epochs": [x["epoch"] for x in frontier],
            "passing_epochs": [x["epoch"] for x in passing], "candidates": candidates}


def common_scene_scores(folders, reference_folder):
    def read(folder):
        with (folder / "val1000/metrics.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        result = {row["image"]: row for row in rows}
        if len(result) != 1000 or len(rows) != 1000:
            raise ValueError(f"Expected 1,000 unique validation scenes: {folder}")
        return result

    paths = [*folders, reference_folder] if reference_folder else folders
    rows = [read(folder) for folder in paths]
    ids = list(rows[0])
    if any(set(row) != set(ids) for row in rows[1:]):
        raise ValueError("Candidate and A1 scene IDs differ")
    scores = [{} for _ in rows]
    counts = {}
    for metric in DIRECTIONS:
        all_values = [tuple(float(row[scene][metric]) for row in rows) for scene in ids]
        common = [values for values in all_values if all(math.isfinite(v) for v in values)]
        if not common:
            raise ValueError(f"No common finite scores for {metric}")
        counts[metric] = len(common)
        for score, values in zip(scores, zip(*common)):
            score[metric] = fmean(values)
    candidates = [{"epoch": i, "scores": score} for i, score in enumerate(scores[:len(folders)], 1)]
    return candidates, (scores[-1] if reference_folder else None), counts


def scratch_train_pairs(pairs):
    indices = sorted(random.Random(SEED).sample(range(len(pairs)), 2000))
    return [pairs[i] for i in indices]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--preset", choices=("warm8000-2x4", SCRATCH_PRESET, SCRATCH_FULL_PRESET),
                        default="warm8000-2x4")
    parser.add_argument("--warm-joint", action="store_true",
                        help="Jointly adapt the B0 encoder and decoder during the warm-start screen")
    parser.add_argument("--init-checkpoint", type=Path,
                        help="Original CDDFuse checkpoint for warm start (default: historical B0)")
    parser.add_argument("--output-dir", type=Path, required=True)
    benchmark = parser.add_mutually_exclusive_group()
    benchmark.add_argument("--reference", type=Path, help="Matched A1's stage2_selection.json")
    benchmark.add_argument("--no-a1", action="store_true",
                           help="Select A2/A3 by their own val1000 Pareto frontier without an A1 pass gate")
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--metric-profile", choices=("paper",), default="paper")
    args = parser.parse_args()
    from_scratch = args.preset in (SCRATCH_PRESET, SCRATCH_FULL_PRESET)
    if args.warm_joint and from_scratch:
        parser.error("--warm-joint requires --preset warm8000-2x4")
    if args.init_checkpoint is not None and from_scratch:
        parser.error("--init-checkpoint requires --preset warm8000-2x4")
    init_checkpoint = None if from_scratch else (args.init_checkpoint or B0)
    if args.arm == "A1" and (args.reference or args.no_a1):
        parser.error("--reference and --no-a1 are only available for A2/A3")
    if args.arm != "A1" and not (args.reference or args.no_a1):
        parser.error("Provide --reference or explicitly select --no-a1 for A2/A3")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the CSAFD V2 screen")
    manifest = DATA / "splits/cddfuse_8000_1000_1000_seed20260924.json"
    splits, _ = manifest_pairs(DATA, manifest)
    if tuple(len(splits[n]) for n in ("train", "val", "test")) != (8000, 1000, 1000):
        raise ValueError("Expected the locked train8000/val1000/test1000 manifest")
    epochs_by_stage = SCRATCH_EPOCHS if from_scratch else STAGE_EPOCHS
    pairs = scratch_train_pairs(splits["train"]) if args.preset == SCRATCH_PRESET else splits["train"]
    train_ids = [optical.stem for optical, _ in pairs]
    protocol = {
        "split_manifest_sha256": sha256_file(manifest),
        "seed": SEED, "epochs": list(epochs_by_stage.values()), "train_pairs": len(pairs), "val_pairs": 1000,
        "input": "full_image", "microbatch": 1, "accumulation": ACCUMULATION_STEPS,
        "optimizer": "Adam", "learning_rates": [SCRATCH_LR] if from_scratch else [5e-5, 1e-5, 1e-6],
        "amp": "float16",
        "stage1_skip_drop": SKIP_DROP, "stage1_fidelity_weight": FIDELITY_WEIGHT,
        "stage2_loss": "mask_aware_fusion_old_gradient_weight_10_no_decomp",
        "metric_profile": args.metric_profile,
    }
    if from_scratch:
        protocol.update({
            "initialization": "from_scratch",
            "train_scene_ids_sha256": hashlib.sha256("\n".join(train_ids).encode("utf-8")).hexdigest(),
            "stage1_trainable": "shared_encoder_and_decomposition_and_decoder",
            "planned_optimizer_updates": sum(epochs_by_stage.values()) * math.ceil(len(pairs) / ACCUMULATION_STEPS),
        })
    else:
        protocol["b0_sha256"] = sha256_file(init_checkpoint)
        if args.warm_joint:
            protocol["adaptation"] = "joint_warm_v2"
            protocol["stage1_trainable"] = "shared_encoder_and_decomposition_and_decoder"
            protocol["learning_rates"] = {str(stage): values for stage, values in WARM_JOINT_LR.items()}
    reference_folder = None
    if args.reference:
        matched = json.loads(args.reference.read_text(encoding="utf-8"))
        if matched["arm"] != "A1" or matched["protocol"] != protocol:
            raise ValueError("Reference must be A1 with the same training and evaluation protocol")
        reference_folder = args.reference.parent / f"stage2_epoch{matched['selected_epoch']:02}"
    seed_everything(SEED)
    model = V2ScreenModel(args.arm).to(args.device)
    if init_checkpoint is not None:
        with torch.serialization.safe_globals([WindowsPath]):
            b0 = torch.load(init_checkpoint, map_location="cpu", weights_only=True)
        model.load_b0_checkpoint(b0)
        del b0
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    if from_scratch:
        write_json(output / "train_scene_ids.json", train_ids)
    write_json(output / "run_metadata.json", {
        "variant": model.variant, "arm": args.arm, "protocol": protocol,
        "split_manifest": str(manifest.resolve()),
        "b0": str(init_checkpoint.resolve()) if init_checkpoint == B0 else None,
        "initialization_checkpoint": str(init_checkpoint.resolve()) if init_checkpoint else None,
        "selection_policy": "pareto_without_a1" if args.no_a1 else "matched_screen",
        "reference": str(args.reference.resolve()) if args.reference else None,
    })
    losses = FP32Losses().to(args.device)
    dataset = OpticalSARDataset(pairs, patch_size=None, training=True)
    candidate_folders = []
    for stage, epochs in epochs_by_stage.items():
        seed_everything(SEED)
        loader = DataLoader(dataset, batch_size=1, shuffle=True, pin_memory=True,
                            generator=torch.Generator().manual_seed(SEED))
        objective = training_objective(model, losses, stage, torch.Generator().manual_seed(SEED + 1))
        optimizer = optimizer_for(model, stage, from_scratch, warm_joint=args.warm_joint)
        scaler = torch.amp.GradScaler("cuda", init_scale=1024)
        best_reconstruction = float("inf")
        for epoch in range(1, epochs + 1):
            set_stage_mode(model, stage, from_scratch, warm_joint=args.warm_joint)
            folder = output / f"stage{stage}_epoch{epoch:02}"
            folder.mkdir()
            stats = train_epoch(model, loader, args.device, stage, optimizer, scaler, losses, None, objective)
            write_json(folder / "train.json", stats)
            path = folder / "model.pth"
            torch.save({"model": model.state_dict(), "arm": args.arm, "variant": model.variant,
                        "stage": stage, "epoch": epoch, "protocol": protocol}, path)
            if stage == 1:
                score = validate_reconstruction(model, splits["val"], args.device, losses, folder)
                if score < best_reconstruction:
                    best_reconstruction = score
                    shutil.copyfile(path, output / "stage1_best.pth")
            else:
                val = folder / "val1000"
                validate_fusion(model, splits["val"], args.device, val, path, manifest, f"CSAFD-V2-{args.arm}")
                candidate_folders.append(folder)
        if stage == 1:
            state = torch.load(output / "stage1_best.pth", map_location="cpu", weights_only=True)
            model.load_state_dict(state["model"], strict=True)
    candidates, reference, counts = common_scene_scores(candidate_folders, reference_folder)
    selection = choose_epoch(candidates, reference)
    selection.update({"arm": args.arm, "protocol": protocol, "common_counts": counts,
                      "reference_scores": reference})
    write_json(output / "stage2_selection.json", selection)
    chosen = output / f"stage2_epoch{selection['selected_epoch']:02}" / "model.pth"
    shutil.copyfile(chosen, output / "stage2_selected.pth")
    print(f"{args.arm} selected epoch={selection['selected_epoch']} screen_pass={selection['screen_pass']}", flush=True)


if __name__ == "__main__":
    main()
