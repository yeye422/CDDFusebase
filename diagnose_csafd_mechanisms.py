"""Frozen P1/P2 inference interventions on the CSAFD val1000 split."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from train_csafd_a2 import (
    DATA, ROOT, CSAFDCDDFuse, FP32Losses, PaperEvaluator, load_checkpoint,
    manifest_pairs, read_pair, sha256_file, write_json, write_rows,
)


RUN = ROOT / "models/csafd_v1_full_scratch_matched16/seed42"
ARMS = ("intact", "zero_base", "zero_detail", "no_cross_modal", "shuffle_matches", "no_cross_scale")
METRICS = ("FMI", "MI", "VIF", "SCD", "Nabf")


def shuffle_matches(weights, valid, generator):
    order = torch.randperm(weights.shape[-2] * weights.shape[-1], generator=generator)
    weights_from_other_queries = weights.flatten(2).index_select(2, order.to(weights.device))
    shuffled = weights_from_other_queries.reshape_as(weights) * (valid > 0)
    mass = shuffled.sum(dim=1, keepdim=True)
    return torch.where(mass > 0, shuffled / mass.clamp_min(1e-12), weights)


def relation_intervention(module, arm, scene):
    stack = ExitStack()
    if arm == "shuffle_matches":
        generator = torch.Generator().manual_seed(42 + int(scene))
        for matcher in (module.detail_level1, module.detail_level2, module.base):
            stack.enter_context(patch.object(
                matcher, "_reweight_matches",
                lambda weights, valid: shuffle_matches(weights, valid, generator),
            ))
    elif arm in {"no_cross_modal", "no_cross_scale"}:
        packed_channels = (0, 1, 2, 3, 4, 6) if arm == "no_cross_modal" else (5,)

        def remove_channels(relation_module, inputs, output):
            relations, diagnostics = output
            for name, relation in relations.items():
                updated = relation.clone()
                updated[:, packed_channels, ...] = 0
                relations[name] = updated
            return relations, diagnostics

        handle = module.register_forward_hook(remove_channels)
        stack.callback(handle.remove)
    return stack


def score_fusion(fused, ycrcb, optical_u8, sar_u8):
    if not torch.isfinite(fused).all():
        raise FloatingPointError("Non-finite fused image")
    ycrcb = ycrcb.copy()
    ycrcb[:, :, 0] = np.rint(fused[0, 0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    bgr = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
    y = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)[:, :, 0]
    return {name: float(getattr(PaperEvaluator, "VIFF" if name == "VIF" else name)(y, optical_u8, sar_u8))
            for name in METRICS}


@torch.inference_mode()
def read_scene(model, losses, pair, device):
    optical, sar, mask, ycrcb, optical_u8, sar_u8, _ = read_pair(pair, device)
    scene = pair[0].stem
    shared = (model.shared_encoder(optical), model.shared_encoder(sar), mask)
    bo, do, bs, ds = model.csafd(*shared)
    base = model.base_fusion(bo + bs)
    detail = model.detail_fusion(do + ds)
    reconstruction = {"image": scene}
    for name, image, b, d, valid in (
        ("optical", optical, bo, do, None), ("sar", sar, bs, ds, mask),
    ):
        intact = losses.reconstruction(image, model.reconstruct(image, b, d), valid)
        reconstruction[name + "_rec"] = float(intact)
        reconstruction[name + "_delta_base"] = float(
            losses.reconstruction(image, model.reconstruct(image, torch.zeros_like(b), d), valid) - intact
        )
        reconstruction[name + "_delta_detail"] = float(
            losses.reconstruction(image, model.reconstruct(image, b, torch.zeros_like(d)), valid) - intact
        )

    fusion = {}
    intact_image = model.reconstruct(optical, base, detail)
    for arm in ARMS:
        if arm == "intact":
            fused = intact_image
        elif arm == "zero_base":
            fused = model.reconstruct(optical, torch.zeros_like(base), detail)
        elif arm == "zero_detail":
            fused = model.reconstruct(optical, base, torch.zeros_like(detail))
        else:
            with relation_intervention(model.csafd.relations, arm, scene):
                b0, d0, b1, d1 = model.csafd(*shared)
            fused = model.reconstruct(optical, model.base_fusion(b0 + b1), model.detail_fusion(d0 + d1))
        fusion[arm] = {"image": scene, **score_fusion(fused, ycrcb, optical_u8, sar_u8),
                       "output_mae": float((fused - intact_image).abs().mean())}
    return reconstruction, fusion


def paired_summary(rows_by_arm):
    result = {arm: {} for arm in ARMS}
    rng = np.random.default_rng(42)
    for metric in METRICS:
        values = np.array([[row[metric] for row in rows_by_arm[arm]] for arm in ARMS])
        values = values[:, np.isfinite(values).all(axis=0)]
        n = values.shape[1]
        draws = rng.integers(n, size=(2000, n)) if n > 1 else None
        for index, arm in enumerate(ARMS):
            diff = values[index] - values[0]
            ci = np.quantile(diff[draws].mean(axis=1), [0.025, 0.975]).tolist() if draws is not None else None
            result[arm][metric] = {
                "n": n, "mean": float(values[index].mean()) if n else None,
                "delta_from_intact": float(diff.mean()) if n else None, "paired_ci95": ci,
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=RUN / "stage2_epoch12/model.pth")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--metric-profile", choices=("paper",), default="paper")
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--scene", help="One val scene ID")
    scope.add_argument("--all", action="store_true", help="All 1000 validation scenes")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the model diagnostic")
    manifest = DATA / "splits/cddfuse_8000_1000_1000_seed20260924.json"
    splits, _ = manifest_pairs(DATA, manifest)
    pairs = splits["val"]
    if len(pairs) != 1000:
        raise ValueError("Expected val1000")
    if args.scene:
        pairs = [pair for pair in pairs if pair[0].stem == args.scene]
        if not pairs:
            parser.error(f"{args.scene} is not a val scene")
    model = CSAFDCDDFuse().to(args.device).eval()
    arm = load_checkpoint(model, args.checkpoint, manifest)
    losses = FP32Losses().to(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    recon_rows = []
    fusion_rows = {arm_name: [] for arm_name in ARMS}
    for index, pair in enumerate(pairs, 1):
        reconstruction, fusion = read_scene(model, losses, pair, args.device)
        recon_rows.append(reconstruction)
        for arm_name in ARMS:
            fusion_rows[arm_name].append(fusion[arm_name])
        if index % 25 == 0 or index == len(pairs):
            print(f"{index}/{len(pairs)}", flush=True)
    write_json(args.output_dir / "reconstruction_summary.json",
               write_rows(args.output_dir / "reconstruction.csv", recon_rows))
    for arm_name, rows in fusion_rows.items():
        write_rows(args.output_dir / f"{arm_name}.csv", rows)
    write_json(args.output_dir / "paired_summary.json", paired_summary(fusion_rows))
    write_json(args.output_dir / "run_metadata.json", {
        "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": sha256_file(args.checkpoint),
        "split_manifest": str(manifest.resolve()), "split_manifest_sha256": sha256_file(manifest),
        "arm": arm, "split": "val", "sample_count": len(pairs), "metric_profile": "paper",
        "scoring_input": "OpenCV YCrCb Y after lossless 8-bit fused RGB conversion",
        "p1_fusion": "Zero one fused branch at the decoder input",
        "p2_shuffle": "Seeded permutation of per-query weight vectors; preserve local valid support",
    })


if __name__ == "__main__":
    main()
