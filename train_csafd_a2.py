"""Train CSAFD on QXS-SAROPT train8000/val1000 with A2 or full training."""

import argparse
import csv
import json
import math
import shutil
from pathlib import Path, WindowsPath

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from cddfuse_lwpd_amp import FP32Losses
from csafd import CSAFDCDDFuse
from train_OS import seed_everything, sha256_file, worker_seed
from utils.dataset_os import OpticalSARDataset, manifest_pairs
from utils.Evaluator import PaperEvaluator
from utils.loss import Fusionloss


ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "datasets" / "QXSLAB_SAROPT"
B0 = ROOT / "models/qxslab_saropt_from_ivf/CDDFuse_OS_20260924_012025/best.pth"
SEED = 42
ACCUMULATION_STEPS = 8
STAGE_EPOCHS = {1: 2, 2: 4}
# Matches the archived original CDDFuse train8000 full-image AMP control.
FULL_STAGE_EPOCHS = {1: 4, 2: 12}
FULL_LR = 1e-4
FULL_ARM = "CSAFD-full"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "train-full", "evaluate"))
    parser.add_argument("--data-root", type=Path, default=DATA)
    parser.add_argument("--split-manifest", type=Path)
    parser.add_argument("--b0", type=Path, help="B0 checkpoint override for the A2 screen")
    parser.add_argument("--checkpoint", type=Path, help="CSAFD epoch checkpoint for evaluate")
    parser.add_argument("--split", choices=("val", "test"), help="Evaluation split (default: val)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--metric-profile", choices=("paper",), default="paper")
    args = parser.parse_args()
    if (args.action == "evaluate") != (args.checkpoint is not None):
        parser.error("--checkpoint is required for evaluate and unavailable for training")
    if args.split is not None and args.action != "evaluate":
        parser.error("--split is only available for evaluate")
    if args.split is None:
        args.split = "val"
    if args.b0 is not None and args.action != "train":
        parser.error("--b0 is only used by the A2 screening action 'train'")
    if args.action == "train" and args.b0 is None:
        args.b0 = B0
    if args.split_manifest is None:
        args.split_manifest = args.data_root / "splits/cddfuse_8000_1000_1000_seed20260924.json"
    return args


def write_json(path, payload):
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def set_stage_train_mode(model, stage, full_training):
    model.train(full_training or stage == 2)
    model.csafd.train()


def configure_stage(model, stage, full_training=False):
    set_stage_train_mode(model, stage, full_training)
    if full_training:
        model.requires_grad_(True)
        # Fusion is outside the reconstruction graph in stage 1.
        modules = (model.shared_encoder, model.csafd, model.decoder)
        if stage == 2:
            modules += (model.base_fusion, model.detail_fusion)
        return torch.optim.Adam(
            (parameter for module in modules for parameter in module.parameters()),
            lr=FULL_LR, weight_decay=0,
        )
    model.requires_grad_(stage == 2)
    model.csafd.requires_grad_(True)
    groups = [{"params": model.csafd.parameters(), "lr": 5e-5 if stage == 1 else 1e-5}]
    if stage == 2:
        groups.extend(
            {"params": module.parameters(), "lr": 1e-6}
            for module in (
                model.shared_encoder, model.base_fusion, model.detail_fusion, model.decoder
            )
        )
    return torch.optim.Adam(groups, weight_decay=0)


def reconstruct(model, optical, sar, features):
    bo, do, bs, ds = features
    return model.reconstruct(optical, bo, do), model.reconstruct(sar, bs, ds)


def stage1_loss(losses, optical, sar, mask, optical_hat, sar_hat):
    optical_rec = losses.reconstruction(optical, optical_hat)
    sar_rec = losses.reconstruction(sar, sar_hat, mask)
    gradient = losses.optical_gradient(optical, optical_hat)
    return optical_rec + sar_rec + 5 * gradient


def train_epoch(model, loader, device, stage, optimizer, scaler, losses, fusion_loss, objective=None):
    total = torch.zeros((), device=device)
    pair_count = len(loader)
    planned_updates = math.ceil(pair_count / ACCUMULATION_STEPS)
    updates = 0
    skipped_updates = 0
    for step, (optical, sar, mask, _) in enumerate(loader, 1):
        window_start = ((step - 1) // ACCUMULATION_STEPS) * ACCUMULATION_STEPS
        window_end = min(window_start + ACCUMULATION_STEPS, pair_count)
        if step == window_start + 1:
            optimizer.zero_grad(set_to_none=True)
        optical, sar, mask = (tensor.to(device, non_blocking=True) for tensor in (optical, sar, mask))
        if objective is not None:
            loss = objective(optical, sar, mask)
        else:
            with torch.autocast("cuda", dtype=torch.float16):
                if stage == 1:
                    encoded = model.encode_pair(optical, sar, mask)
                    optical_hat, sar_hat = reconstruct(model, optical, sar, encoded)
                else:
                    fused = model(optical, sar, mask)
            if stage == 1:
                loss = stage1_loss(losses, optical, sar, mask, optical_hat, sar_hat)
            else:
                loss = fusion_loss(optical, sar, fused.float())[0]
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at stage {stage}, pair {step}")
        scaler.scale(loss / (window_end - window_start)).backward()
        total += loss.detach()
        if step == window_end:
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped_updates += int(scaler.get_scale() < scale)
            updates += 1
            if updates % 50 == 0 or step == pair_count:
                print(f"stage={stage} pairs={step}/{pair_count} updates={updates}/{planned_updates}"
                      f" loss={float(total / step):.6f} AMP_skipped={skipped_updates}", flush=True)
    return {"loss": float(total / pair_count), "planned_updates": planned_updates,
            "optimizer_updates": updates - skipped_updates, "amp_skipped_updates": skipped_updates}


def read_pair(pair, device):
    optical_path, sar_path = pair
    bgr = cv2.imread(str(optical_path), cv2.IMREAD_COLOR)
    sar_u8 = cv2.imread(str(sar_path), cv2.IMREAD_GRAYSCALE)
    if bgr is None or sar_u8 is None or bgr.shape[:2] != sar_u8.shape:
        raise ValueError(f"Unreadable or mismatched validation pair: {optical_path}, {sar_path}")
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    optical_u8 = ycrcb[:, :, 0].copy()
    optical = torch.from_numpy(optical_u8)[None, None].to(device, torch.float32) / 255
    sar = torch.from_numpy(sar_u8)[None, None].to(device, torch.float32) / 255
    return optical, sar, (sar > 0).float(), ycrcb, optical_u8, sar_u8, bgr


def summarize(rows, fields):
    summary = {}
    for name in fields:
        finite = np.asarray([row[name] for row in rows], dtype=np.float64)
        finite = finite[np.isfinite(finite)]
        summary[name] = {
            "mean": float(finite.mean()) if finite.size else None,
            "std": float(finite.std()) if finite.size else None,
            "n": int(finite.size),
        }
    return summary


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return summarize(rows, list(rows[0])[1:])


@torch.inference_mode()
def validate_reconstruction(model, pairs, device, losses, output):
    model.eval()
    rows = []
    for pair in pairs:
        optical, sar, mask, *_ = read_pair(pair, device)
        bo, do, bs, ds = model.encode_pair(optical, sar, mask)
        optical_hat, sar_hat = reconstruct(model, optical, sar, (bo, do, bs, ds))
        row = {"image": pair[0].stem, "selection_loss": float(
            stage1_loss(losses, optical, sar, mask, optical_hat, sar_hat)
        )}
        for name, source, base, detail, reconstructed, valid in (
            ("optical", optical, bo, do, optical_hat, None),
            ("sar", sar, bs, ds, sar_hat, mask),
        ):
            rec = losses.reconstruction(source, reconstructed, valid)
            no_base = model.reconstruct(source, torch.zeros_like(base), detail)
            no_detail = model.reconstruct(source, base, torch.zeros_like(detail))
            row[f"{name}_rec"] = float(rec)
            row[f"{name}_delta_base"] = float(losses.reconstruction(source, no_base, valid) - rec)
            row[f"{name}_delta_detail"] = float(losses.reconstruction(source, no_detail, valid) - rec)
        if not all(np.isfinite(value) for key, value in row.items() if key != "image"):
            raise FloatingPointError(f"Non-finite reconstruction for {pair[0].stem}")
        rows.append(row)
    summary = write_rows(output / "reconstruction.csv", rows)
    write_json(output / "reconstruction_summary.json", summary)
    return summary["selection_loss"]["mean"]


@torch.inference_mode()
def validate_fusion(model, pairs, device, output, checkpoint_path, manifest_path, arm="A2", split="val"):
    model.eval()
    output.mkdir(parents=True, exist_ok=False)
    rgb_dir = output / "rgb"
    rgb_dir.mkdir()
    if split == "test":
        (output / "gray").mkdir()
        (output / "preview").mkdir()
    rows = []
    for index, pair in enumerate(pairs, 1):
        optical, sar, mask, ycrcb, optical_u8, sar_u8, optical_bgr = read_pair(pair, device)
        fused = model(optical, sar, mask)
        if not torch.isfinite(fused).all():
            raise FloatingPointError(f"Non-finite fusion for {pair[0].stem}")
        fused_u8 = np.rint(fused[0, 0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        ycrcb[:, :, 0] = fused_u8
        bgr = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
        filename = f"{pair[0].stem}.png"
        images = {rgb_dir / filename: bgr}
        if split == "test":
            sar_bgr = cv2.cvtColor(sar_u8, cv2.COLOR_GRAY2BGR)
            images[output / "gray" / filename] = fused_u8
            images[output / "preview" / filename] = np.concatenate((optical_bgr, sar_bgr, bgr), axis=1)
        for path, image in images.items():
            if not cv2.imwrite(str(path), image):
                raise OSError(f"Could not save fusion image: {path}")
        scored_y = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)[:, :, 0]
        values = PaperEvaluator.metric_vector(scored_y, optical_u8, sar_u8)
        rows.append({"image": pair[0].stem, **dict(zip(PaperEvaluator.METRIC_NAMES, map(float, values)))})
        if index % 100 == 0 or index == len(pairs):
            print(f"{split} fusion {index}/{len(pairs)}  {output.name}", flush=True)
    summary = write_rows(output / "metrics.csv", rows)
    write_json(output / "metrics_summary.json", summary)
    write_json(output / "run_metadata.json", {
        "variant": CSAFDCDDFuse.variant, "arm": arm, "split": split,
        "sample_count": len(pairs), "metric_profile": "paper",
        "output_policy": "clamp_round_uint8_optical_chroma",
        "scoring_input": "OpenCV YCrCb Y from lossless 8-bit fused RGB",
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "split_manifest": str(manifest_path.resolve()),
        "split_manifest_sha256": sha256_file(manifest_path),
        "metrics": "metrics.csv",
    })
    return summary["FMI"]["mean"]


def load_checkpoint(model, path, manifest_path, expected_arm=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    arm = checkpoint["arm"]
    if checkpoint["variant"] != model.variant or arm not in {"A2", FULL_ARM}:
        raise ValueError(f"Expected CSAFD checkpoint: {path}")
    if expected_arm is not None and arm != expected_arm:
        raise ValueError(f"Expected {expected_arm} checkpoint, got {arm}")
    if checkpoint["split_manifest_sha256"] != sha256_file(manifest_path):
        raise ValueError("Checkpoint and validation manifests differ")
    model.load_state_dict(checkpoint["model"], strict=True)
    return arm


def train(args, splits, model, device):
    full_training = args.action == "train-full"
    arm = FULL_ARM if full_training else "A2"
    stage_epochs = FULL_STAGE_EPOCHS if full_training else STAGE_EPOCHS
    if full_training:
        initialization = {"initialization": "from_scratch", "lr": FULL_LR}
    else:
        # The archived CLI arguments contain pathlib.WindowsPath values.
        with torch.serialization.safe_globals([WindowsPath]):
            b0 = torch.load(args.b0, map_location="cpu", weights_only=True)
        initialization = {
            "initialization": "b0_warm_start", "b0": str(args.b0.resolve()),
            "b0_sha256": sha256_file(args.b0), "loaded_b0": model.load_b0_checkpoint(b0),
        }
        del b0
    args.output_dir.mkdir(parents=True, exist_ok=False)
    manifest_sha = sha256_file(args.split_manifest)
    write_json(args.output_dir / "run_metadata.json", {
        "variant": model.variant, "arm": arm, "seed": SEED, "amp": "float16",
        **initialization,
        "split_manifest": str(args.split_manifest.resolve()), "split_manifest_sha256": manifest_sha,
        "epochs": stage_epochs, "training_input": "full_image",
        "activation_checkpointing": True,
        "batch_size": 1, "gradient_accumulation_steps": ACCUMULATION_STEPS,
        "effective_batch_size": ACCUMULATION_STEPS,
        "planned_optimizer_updates": (
            sum(stage_epochs.values()) * math.ceil(len(splits["train"]) / ACCUMULATION_STEPS)
        ),
        "stage1_selection": "minimum full-image reconstruction objective",
        "stage2_selection": "maximum finite-mean full-image FMI",
        "stage2_objective": "original Fusionloss (unmasked maxima), no decomposition penalty",
    })
    losses = FP32Losses().to(device)
    fusion_loss = Fusionloss().to(device)
    dataset = OpticalSARDataset(splits["train"], training=True, patch_size=None)
    for stage, epochs in stage_epochs.items():
        seed_everything(SEED)
        loader = DataLoader(
            dataset, batch_size=1, shuffle=True, pin_memory=True, num_workers=0,
            worker_init_fn=worker_seed, generator=torch.Generator().manual_seed(SEED),
        )
        optimizer = configure_stage(model, stage, full_training)
        scaler = torch.amp.GradScaler("cuda", init_scale=1024)
        best_path = args.output_dir / f"stage{stage}_best.pth"
        best_score = float("-inf")
        for epoch in range(1, epochs + 1):
            epoch_dir = args.output_dir / f"stage{stage}_epoch{epoch:02}"
            epoch_dir.mkdir()
            # Validation puts every module in eval mode. Restore the phase-specific modes.
            set_stage_train_mode(model, stage, full_training)
            stats = train_epoch(model, loader, device, stage, optimizer, scaler, losses, fusion_loss)
            checkpoint_path = epoch_dir / "model.pth"
            torch.save({
                "variant": model.variant, "arm": arm, "stage": stage, "epoch": epoch,
                "model": model.state_dict(), "split_manifest_sha256": manifest_sha,
            }, checkpoint_path)
            write_json(epoch_dir / "train.json", stats)
            if stage == 1:
                score = -validate_reconstruction(model, splits["val"], device, losses, epoch_dir)
            else:
                score = validate_fusion(
                    model, splits["val"], device, epoch_dir / "val1000",
                    checkpoint_path, args.split_manifest, arm,
                )
            if score is not None and score > best_score:
                best_score = score
                shutil.copyfile(checkpoint_path, best_path)
            print(f"stage={stage} epoch={epoch} selection_score={score}", flush=True)
        if not best_path.is_file():
            raise RuntimeError(f"No valid stage {stage} checkpoint was selected")
        if stage == 1:
            load_checkpoint(model, best_path, args.split_manifest, expected_arm=arm)
            if not full_training:
                validate_fusion(model, splits["val"], device, args.output_dir / "stage1_best_val1000",
                                best_path, args.split_manifest, arm)
        print(f"stage={stage} best={best_path.resolve()}", flush=True)


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for CSAFD")
    device = torch.device(args.device)
    splits, _ = manifest_pairs(args.data_root, args.split_manifest)
    if tuple(len(splits[name]) for name in ("train", "val", "test")) != (8000, 1000, 1000):
        raise ValueError("Expected the locked 8000/1000/1000 manifest")
    seed_everything(SEED)
    model = CSAFDCDDFuse(activation_checkpointing=args.action != "evaluate").to(device)
    if args.action != "evaluate":
        train(args, splits, model, device)
    else:
        arm = load_checkpoint(model, args.checkpoint, args.split_manifest)
        validate_fusion(model, splits[args.split], device, args.output_dir,
                        args.checkpoint, args.split_manifest, arm, split=args.split)


if __name__ == "__main__":
    main()
