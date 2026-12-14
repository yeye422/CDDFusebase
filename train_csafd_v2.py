"""Matched B0-hot-start CSAFD V2 A1/A2/A3 screen on train8000 and val1000."""

import argparse
import csv
import json
import math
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


def optimizer_for(model, stage):
    model.requires_grad_(stage == 2).train(stage == 2)
    model.decomposition.requires_grad_(True).train()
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
        optical_error = F.smooth_l1_loss(bo.float() + do.float(), xo.float(), reduction="mean")
        sar_error = F.smooth_l1_loss(bs.float() + ds.float(), xs.float(), reduction="none")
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="A1's stage2_selection.json (required for A2/A3)")
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--metric-profile", choices=("paper",), default="paper")
    args = parser.parse_args()
    if bool(args.reference) != (args.arm != "A1"):
        parser.error("Provide --reference for A2/A3 only")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the CSAFD V2 screen")
    manifest = DATA / "splits/cddfuse_8000_1000_1000_seed20260924.json"
    splits, _ = manifest_pairs(DATA, manifest)
    if tuple(len(splits[n]) for n in ("train", "val", "test")) != (8000, 1000, 1000):
        raise ValueError("Expected the locked train8000/val1000/test1000 manifest")
    protocol = {
        "split_manifest_sha256": sha256_file(manifest), "b0_sha256": sha256_file(B0),
        "seed": SEED, "epochs": list(STAGE_EPOCHS.values()), "train_pairs": 8000, "val_pairs": 1000,
        "input": "full_image", "microbatch": 1, "accumulation": ACCUMULATION_STEPS,
        "optimizer": "Adam", "learning_rates": [5e-5, 1e-5, 1e-6], "amp": "float16",
        "stage1_skip_drop": SKIP_DROP, "stage1_fidelity_weight": FIDELITY_WEIGHT,
        "stage2_loss": "mask_aware_fusion_old_gradient_weight_10_no_decomp",
        "metric_profile": args.metric_profile,
    }
    reference_folder = None
    if args.reference:
        matched = json.loads(args.reference.read_text(encoding="utf-8"))
        if matched["arm"] != "A1" or matched["protocol"] != protocol:
            raise ValueError("Reference must be A1 with the same training and evaluation protocol")
        reference_folder = args.reference.parent / f"stage2_epoch{matched['selected_epoch']:02}"
    seed_everything(SEED)
    model = V2ScreenModel(args.arm).to(args.device)
    with torch.serialization.safe_globals([WindowsPath]):
        b0 = torch.load(B0, map_location="cpu", weights_only=True)
    model.load_b0_checkpoint(b0)
    del b0
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "run_metadata.json", {
        "variant": model.variant, "arm": args.arm, "protocol": protocol,
        "split_manifest": str(manifest.resolve()), "b0": str(B0.resolve()),
        "reference": str(args.reference.resolve()) if args.reference else None,
    })
    losses = FP32Losses().to(args.device)
    dataset = OpticalSARDataset(splits["train"], patch_size=None, training=True)
    candidate_folders = []
    for stage, epochs in STAGE_EPOCHS.items():
        seed_everything(SEED)
        loader = DataLoader(dataset, batch_size=1, shuffle=True, pin_memory=True,
                            generator=torch.Generator().manual_seed(SEED))
        objective = training_objective(model, losses, stage, torch.Generator().manual_seed(SEED + 1))
        optimizer = optimizer_for(model, stage)
        scaler = torch.amp.GradScaler("cuda", init_scale=1024)
        best_reconstruction = float("inf")
        for epoch in range(1, epochs + 1):
            model.train(stage == 2)
            model.decomposition.train()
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
