"""Formal paper-profile inference for a trained CST-Fuse V3 checkpoint."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from cst_fuse_v3.model import CSTFuseV3
from utils.Evaluator import PaperEvaluator
from utils.dataset_os import manifest_pairs


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("../datasets/QXSLAB_SAROPT"))
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--metric-profile", choices=("paper",), default="paper")
    parser.add_argument("--max-images", type=int)
    return parser.parse_args()


def read_pair(pair, device):
    optical_bgr = cv2.imread(str(pair[0]), cv2.IMREAD_COLOR)
    sar_u8 = cv2.imread(str(pair[1]), cv2.IMREAD_GRAYSCALE)
    if optical_bgr is None or sar_u8 is None:
        raise ValueError(f"Cannot read pair {pair}")
    ycc = cv2.cvtColor(optical_bgr, cv2.COLOR_BGR2YCrCb)
    optical_y = ycc[:, :, 0]
    optical = torch.from_numpy(optical_y)[None, None].float().to(device) / 255.0
    sar = torch.from_numpy(sar_u8)[None, None].float().to(device) / 255.0
    return optical_bgr, ycc, sar_u8, optical, sar


def save_outputs(root: Path, stem: str, fused: np.ndarray, optical_bgr, ycc, sar):
    fused_ycc = ycc.copy()
    fused_ycc[:, :, 0] = fused
    fused_bgr = cv2.cvtColor(fused_ycc, cv2.COLOR_YCrCb2BGR)
    cv2.imwrite(str(root / "gray" / f"{stem}.png"), fused)
    cv2.imwrite(str(root / "rgb" / f"{stem}.png"), fused_bgr)
    optical_gray = ycc[:, :, 0]
    preview = np.concatenate(
        (
            cv2.cvtColor(optical_gray, cv2.COLOR_GRAY2BGR),
            cv2.cvtColor(sar, cv2.COLOR_GRAY2BGR),
            fused_bgr,
        ),
        axis=1,
    )
    cv2.imwrite(str(root / "preview" / f"{stem}.png"), preview)
    return cv2.cvtColor(fused_bgr, cv2.COLOR_BGR2YCrCb)[:, :, 0]


def main():
    os.chdir(Path(__file__).resolve().parents[1])
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but this interpreter has no CUDA support")
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing result directory: {args.output_dir}")
    for name in ("gray", "rgb", "preview"):
        (args.output_dir / name).mkdir(parents=True, exist_ok=False)
    splits, manifest = manifest_pairs(args.data_root, args.split_manifest)
    pairs = splits[args.split]
    if args.max_images:
        pairs = pairs[: args.max_images]
    if args.split == "test" and args.max_images is None and len(pairs) != 1000:
        raise ValueError("Formal test requires exactly 1000 locked test pairs")
    state = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    model = CSTFuseV3().to(args.device)
    model.load_state_dict(state["model"])
    model.eval()
    rows = []
    inference_times = []
    residual_rms = {name: [] for name in ("ll2", "h2", "h1")}
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for index, pair in enumerate(pairs, 1):
            optical_bgr, ycc, sar_u8, optical, sar = read_pair(pair, args.device)
            if args.device == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            output = model(optical, sar, clamp=True, return_details=True)
            if args.device == "cuda":
                torch.cuda.synchronize()
            inference_times.append(time.perf_counter() - started)
            fused = (output.fused[0, 0].cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
            scored_y = save_outputs(args.output_dir, pair[0].stem, fused, optical_bgr, ycc, sar_u8)
            values = PaperEvaluator.metric_vector(scored_y, ycc[:, :, 0], sar_u8)
            row = {"image": pair[0].stem}
            row.update(dict(zip(PaperEvaluator.METRIC_NAMES, map(float, values))))
            rows.append(row)
            for name, residual in output.residuals.items():
                residual_rms[name].append(float(residual.square().mean().sqrt()))
            if index == 1 or index % 50 == 0:
                print(f"{index}/{len(pairs)}", flush=True)
    metrics_path = args.output_dir / "metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image", *PaperEvaluator.METRIC_NAMES])
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for name in PaperEvaluator.METRIC_NAMES:
        finite = np.asarray([row[name] for row in rows], dtype=np.float64)
        finite = finite[np.isfinite(finite)]
        summary[name] = {"mean": float(finite.mean()), "std": float(finite.std()), "count": int(finite.size)}
    metadata = {
        "checkpoint": args.checkpoint.as_posix(),
        "checkpoint_sha256": sha256(args.checkpoint),
        "split": args.split,
        "split_manifest": args.split_manifest.as_posix(),
        "split_manifest_sha256": sha256(args.split_manifest),
        "sample_count": len(rows),
        "scene_ids": [row["image"] for row in rows],
        "metric_profile": "paper",
        "scoring_input": "saved_uint8_rgb_opencv_ycrcb_y",
        "output_policy": "clamp_then_round_uint8",
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "mean_inference_ms": float(np.mean(inference_times) * 1000),
        "peak_cuda_memory_bytes": int(torch.cuda.max_memory_allocated()) if args.device == "cuda" else None,
        "residual_rms": {name: float(np.mean(values)) for name, values in residual_rms.items()},
        "source_sha256": {
            name: sha256(Path(__file__).resolve().parent / name)
            for name in ("model.py", "cst_encoder.py", "cst_wavelet.py", "cst_lcr.py", "cst_oar_mr.py")
        },
        "manifest_metadata": {key: value for key, value in manifest.items() if key != "splits"},
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(args.output_dir, flush=True)


if __name__ == "__main__":
    main()
