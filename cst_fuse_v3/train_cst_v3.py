"""Train CST-Fuse V3 from scratch on the locked QXS-SAROPT split."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from cst_fuse_v3.cst_losses import (
    RealFusionLoss,
    SourceReconstructionHead,
    SourceReconstructionLoss,
    range_loss,
)
from cst_fuse_v3.cst_spirl import FourStateGenerator, InteractionResponseLoss
from cst_fuse_v3.model import CSTFuseV3
from utils.dataset_os import OpticalSARDataset, manifest_pairs


class FullImageDataset(OpticalSARDataset):
    def _choose_crop(self, mask):
        if mask.shape != (self.patch_size, self.patch_size):
            raise ValueError(f"Expected full {self.patch_size}x{self.patch_size} image")
        return 0, 0


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("../datasets/QXSLAB_SAROPT"))
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--band-statistics", type=Path, required=True)
    parser.add_argument("--structure-mask-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("models/cst_fuse_v3"))
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--arm", choices=("arch", "aug", "separate", "full"), default="full")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--accumulation-steps", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--clip-grad", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--spirl-every", type=int, default=64)
    parser.add_argument("--spirl-crop", type=int, default=128)
    parser.add_argument("--sar-representation", choices=("display", "intensity", "log_intensity", "amplitude"), default="display")
    parser.add_argument("--looks", type=float, default=4.0)
    parser.add_argument("--lambda-rec", type=float, default=0.1)
    parser.add_argument("--lambda-transfer", type=float, default=0.25)
    parser.add_argument("--lambda-noise", type=float, default=0.12)
    parser.add_argument("--lambda-interaction", type=float, default=0.15)
    parser.add_argument("--lambda-range", type=float, default=0.05)
    parser.add_argument("--resume", type=Path, help="Resume only the same CST V3 run")
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-val-samples", type=int)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_structure_mask(folder: Path, scene: str, shape, device) -> torch.Tensor:
    candidates = [folder / f"{scene}{suffix}" for suffix in (".png", ".tif", ".tiff", ".bmp")]
    path = next((candidate for candidate in candidates if candidate.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"Missing audited structure mask for scene {scene} in {folder}")
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.shape != tuple(shape):
        raise ValueError(f"Invalid structure mask {path}; expected shape {tuple(shape)}")
    return torch.from_numpy(mask > 0).to(device=device).float()[None, None]


def crop_together(tensors: list[torch.Tensor], size: int):
    height, width = tensors[0].shape[-2:]
    if size > min(height, width):
        raise ValueError("SPIRL crop exceeds the source image")
    mask = tensors[-1]
    positives = (mask[0, 0] > 0).nonzero(as_tuple=False)
    if positives.numel():
        point = positives[random.randrange(len(positives))]
        top_min, top_max = max(0, int(point[0]) - size + 1), min(int(point[0]), height - size)
        left_min, left_max = max(0, int(point[1]) - size + 1), min(int(point[1]), width - size)
        top = random.randint(top_min, top_max)
        left = random.randint(left_min, left_max)
    else:
        top = random.randint(0, height - size)
        left = random.randint(0, width - size)
    return [tensor[..., top : top + size, left : left + size] for tensor in tensors]


def stage(epoch: int) -> str:
    if epoch <= 4:
        return "source_reconstruction"
    if epoch <= 6:
        return "fusion_warmup"
    return "joint"


def configure_trainable(model, optical_head, sar_head, current_stage: str) -> None:
    for parameter in model.parameters():
        parameter.requires_grad_(current_stage != "source_reconstruction")
    for parameter in model.encoder.parameters():
        parameter.requires_grad_(True)
    for head in (optical_head, sar_head):
        for parameter in head.parameters():
            parameter.requires_grad_(True)


def build_loader(pairs, args, training: bool):
    limit = args.max_train_samples if training else args.max_val_samples
    dataset = FullImageDataset(
        pairs,
        patch_size=256,
        training=training,
        augment=training,
        limit=limit,
    )
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=training,
        num_workers=args.num_workers,
        pin_memory=args.device == "cuda",
    )


def run_epoch(
    model,
    optical_head,
    sar_head,
    loader,
    args,
    epoch,
    optimizer=None,
    scaler=None,
):
    training = optimizer is not None
    current_stage = stage(epoch)
    configure_trainable(model, optical_head, sar_head, current_stage)
    model.encoder.shared.checkpoint_blocks = (
        training and args.device == "cuda" and current_stage != "source_reconstruction"
    )
    for module in (model, optical_head, sar_head):
        module.train(training)
    fusion_loss = RealFusionLoss()
    reconstruction_loss = SourceReconstructionLoss().to(args.device)
    spirl_loss = InteractionResponseLoss()
    generator = FourStateGenerator(representation=args.sar_representation, looks=args.looks).to(args.device)
    totals: dict[str, list[float]] = {}
    if training:
        optimizer.zero_grad(set_to_none=True)
    for index, (optical, sar, _, scenes) in enumerate(loader):
        optical = optical.to(args.device, non_blocking=True)
        sar = sar.to(args.device, non_blocking=True)
        amp = args.device == "cuda" and not args.no_amp
        with torch.autocast(device_type=args.device, dtype=torch.float16, enabled=amp):
            optical_encoded, sar_encoded = model.encoder(optical, sar)
            optical_reconstruction = optical_head(optical_encoded)
            sar_reconstruction = sar_head(sar_encoded)
            with torch.autocast(device_type=args.device, enabled=False):
                rec = reconstruction_loss(optical.float(), optical_reconstruction.float()) + reconstruction_loss(
                    sar.float(), sar_reconstruction.float()
                )
            parts = {"reconstruction": rec}
            if current_stage == "source_reconstruction":
                total = rec
            else:
                fused = model.fuse_encoded(
                    optical, sar, optical_encoded, sar_encoded, clamp=False,
                )
                with torch.autocast(device_type=args.device, enabled=False):
                    clean = fusion_loss(optical.float(), sar.float(), fused.float())
                    output_range = range_loss(fused.float())
                    total = clean["total"] + args.lambda_rec * rec + args.lambda_range * output_range
                parts.update(fusion=clean["total"], range=output_range)
                use_spirl = training and index % args.spirl_every == 0 and args.arm in ("aug", "separate", "full")
                if use_spirl:
                    if args.arm in ("separate", "full"):
                        if args.structure_mask_dir is None:
                            raise ValueError(f"--structure-mask-dir is required for arm={args.arm}")
                        mask = load_structure_mask(args.structure_mask_dir, scenes[0], sar.shape[-2:], sar.device)
                    else:
                        mask = torch.zeros_like(sar)
                    crop_o, crop_s, crop_m = crop_together([optical, sar, mask], args.spirl_crop)
                    dose = random.choice((0.5, 1.0, 1.5))
                    with torch.autocast(device_type=args.device, enabled=False):
                        states = generator(crop_s.float(), crop_m.float(), dose)
                    ramp = min(1.0, max(0.0, (epoch - 4) / 2.0))
                    f00 = model(crop_o, states.s00, clamp=False)
                    f01 = model(crop_o, states.s01, clamp=False)
                    if args.arm == "aug":
                        with torch.autocast(device_type=args.device, enabled=False):
                            augmentation = (f01.float() - f00.detach().float()).abs().mean()
                        total = total + ramp * args.lambda_noise * augmentation
                        parts["augmentation_consistency"] = augmentation
                    else:
                        f10 = model(crop_o, states.s10, clamp=False)
                        f11 = model(crop_o, states.s11, clamp=False)
                        with torch.autocast(device_type=args.device, enabled=False):
                            responses = spirl_loss(
                                f00.float(), f10.float(), f01.float(), f11.float(),
                                states.structure_change.float(), crop_m.float(),
                            )
                        total = total + ramp * (
                            args.lambda_noise * responses["noise"]
                            + args.lambda_transfer * responses["transfer"]
                        )
                        if args.arm == "full":
                            total = total + ramp * args.lambda_interaction * responses["interaction"]
                        parts.update({f"spirl_{key}": value for key, value in responses.items()})
        if training:
            scaled = total / args.accumulation_steps
            scaler.scale(scaled).backward() if scaler is not None else scaled.backward()
            boundary = (index + 1) % args.accumulation_steps == 0 or index + 1 == len(loader)
            if boundary:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    [p for group in optimizer.param_groups for p in group["params"] if p.grad is not None],
                    args.clip_grad,
                )
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                parts["gradient_norm"] = grad_norm
        parts["total"] = total
        for key, value in parts.items():
            totals.setdefault(key, []).append(float(value.detach()))
    return {key: float(np.mean(values)) for key, values in totals.items()}


def main():
    os.chdir(Path(__file__).resolve().parents[1])
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but this interpreter has no CUDA support")
    if args.batch_size != 1:
        raise ValueError("The formal V3 protocol fixes batch size to 1")
    if args.arm in ("separate", "full") and args.structure_mask_dir is None:
        raise ValueError(f"--structure-mask-dir is required for arm={args.arm}")
    seed_everything(args.seed)
    splits, manifest = manifest_pairs(args.data_root, args.split_manifest)
    if tuple(len(splits[name]) for name in ("train", "val", "test")) != (8000, 1000, 1000):
        raise ValueError("CST V3 expects the locked 8000/1000/1000 split")
    train_loader = build_loader(splits["train"], args, True)
    val_loader = build_loader(splits["val"], args, False)
    model = CSTFuseV3().to(args.device)
    statistics = json.loads(args.band_statistics.read_text(encoding="utf-8"))
    model.reconstruction.set_band_statistics(statistics)
    optical_head = SourceReconstructionHead().to(args.device)
    sar_head = SourceReconstructionHead().to(args.device)
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(optical_head.parameters()) + list(sar_head.parameters()),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    amp = args.device == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, enabled=amp) if args.device == "cuda" else None
    run_dir = args.output_dir / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    start_epoch = 1
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if state["arm"] != args.arm or state["seed"] != args.seed:
            raise ValueError("Resume checkpoint belongs to a different V3 run")
        model.load_state_dict(state["model"])
        optical_head.load_state_dict(state["optical_head"])
        sar_head.load_state_dict(state["sar_head"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = state["epoch"] + 1
        del state
    config = vars(args).copy()
    source_files = (
        "model.py", "cst_encoder.py", "cst_wavelet.py", "cst_lcr.py",
        "cst_oar_mr.py", "cst_spirl.py", "cst_losses.py", "train_cst_v3.py",
    )
    source_sha256 = {
        name: sha256(Path(__file__).resolve().parent / name) for name in source_files
    }
    config.update(
        split_manifest_sha256=sha256(args.split_manifest),
        band_statistics_sha256=sha256(args.band_statistics),
        train_pairs=len(splits["train"]),
        val_pairs=len(splits["val"]),
        test_pairs=len(splits["test"]),
        manifest_metadata={key: value for key, value in manifest.items() if key != "splits"},
        source_sha256=source_sha256,
    )
    write_json(run_dir / "config.json", {key: str(value) if isinstance(value, Path) else value for key, value in config.items()})
    history_path = run_dir / "history.csv"
    metric_names = (
        "total", "reconstruction", "fusion", "range", "gradient_norm",
        "spirl_transfer", "spirl_noise", "spirl_interaction",
        "spirl_interaction_magnitude", "augmentation_consistency",
    )
    history_fields = [
        "epoch", "stage", "seconds",
        *[f"train_{name}" for name in metric_names],
        *[f"val_{name}" for name in metric_names],
    ]
    for epoch in range(start_epoch, args.epochs + 1):
        started = time.time()
        train_metrics = run_epoch(model, optical_head, sar_head, train_loader, args, epoch, optimizer, scaler)
        with torch.no_grad():
            val_metrics = run_epoch(model, optical_head, sar_head, val_loader, args, epoch)
        checkpoint = run_dir / f"epoch_{epoch:03d}.pth"
        torch.save(
            {
                "epoch": epoch,
                "arm": args.arm,
                "seed": args.seed,
                "model": model.state_dict(),
                "optical_head": optical_head.state_dict(),
                "sar_head": sar_head.state_dict(),
                "optimizer": optimizer.state_dict(),
                "band_statistics": statistics,
                "source_sha256": source_sha256,
            },
            checkpoint,
        )
        write_json(
            run_dir / f"epoch_{epoch:03d}.sha256.json",
            {"checkpoint": checkpoint.as_posix(), "sha256": sha256(checkpoint)},
        )
        row = {"epoch": epoch, "stage": stage(epoch), "seconds": time.time() - started}
        row.update({f"train_{key}": value for key, value in train_metrics.items()})
        row.update({f"val_{key}": value for key, value in val_metrics.items()})
        exists = history_path.exists()
        with history_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=history_fields)
            if not exists:
                writer.writeheader()
            writer.writerow(row)
        print(f"epoch {epoch:02d}/{args.epochs} stage={stage(epoch)} train={train_metrics['total']:.6f} val={val_metrics['total']:.6f}", flush=True)


if __name__ == "__main__":
    main()
