"""Calibrate fixed band statistics or diagnose one CST-Fuse V3 scene."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch

from cst_fuse_v3.cst_spirl import FourStateGenerator
from cst_fuse_v3.cst_losses import gradient_magnitude
from cst_fuse_v3.cst_wavelet import HaarDWT2D
from cst_fuse_v3.model import CSTFuseV3
from utils.dataset_os import manifest_pairs


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-root", type=Path, default=Path("../datasets/QXSLAB_SAROPT"))
    common.add_argument("--split-manifest", type=Path, required=True)
    common.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    calibrate = sub.add_parser("calibrate", parents=[common])
    calibrate.add_argument("--output", type=Path, required=True)
    calibrate.add_argument("--histogram-bins", type=int, default=65536)
    diagnose = sub.add_parser("scene", parents=[common])
    diagnose.add_argument("--checkpoint", type=Path, required=True)
    diagnose.add_argument("--scene-id", required=True)
    diagnose.add_argument("--structure-mask", type=Path)
    diagnose.add_argument("--output-dir", type=Path, required=True)
    diagnose.add_argument("--sar-representation", choices=("display", "intensity", "log_intensity", "amplitude"), default="display")
    return root


class Accumulator:
    def __init__(self, channels: int, bins: int, maximum: float):
        self.count = torch.zeros(channels, dtype=torch.float64)
        self.total = torch.zeros(channels, dtype=torch.float64)
        self.total2 = torch.zeros(channels, dtype=torch.float64)
        self.hist = torch.zeros(channels, bins, dtype=torch.int64)
        self.maximum = maximum

    def add(self, value: torch.Tensor):
        value = value.detach().double().cpu().reshape(value.shape[1], -1)
        self.count += value.shape[1]
        self.total += value.sum(1)
        self.total2 += value.square().sum(1)
        for channel in range(value.shape[0]):
            self.hist[channel] += torch.histc(value[channel].abs().float(), self.hist.shape[1], 0, self.maximum).long()

    def result(self):
        mean = self.total / self.count
        variance = self.total2 / self.count - mean.square()
        q95 = []
        for histogram in self.hist:
            target = int(np.ceil(0.95 * int(histogram.sum())))
            index = int(torch.searchsorted(histogram.cumsum(0), torch.tensor(target)))
            q95.append((index + 0.5) / self.hist.shape[1] * self.maximum)
        return {"mean": mean.tolist(), "std": variance.clamp_min(1e-12).sqrt().tolist(), "q95": q95}


def image_tensor(path: Path, optical: bool, device):
    if optical:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        array = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)[:, :, 0]
    else:
        array = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if array is None:
        raise ValueError(f"Cannot read {path}")
    return torch.from_numpy(array)[None, None].float().to(device) / 255.0


def bands(dwt, image):
    level1 = dwt(image)
    level2 = dwt(level1.ll)
    return {"ll2": level2.ll, "h2": level2.high[:, 0], "h1": level1.high[:, 0]}


def calibrate(args, pairs):
    dwt = HaarDWT2D().to(args.device)
    accumulators = {
        source: {
            "ll2": Accumulator(1, args.histogram_bins, 4.0),
            "h2": Accumulator(3, args.histogram_bins, 2.0),
            "h1": Accumulator(3, args.histogram_bins, 2.0),
        }
        for source in ("optical", "sar")
    }
    with torch.inference_mode():
        for index, pair in enumerate(pairs, 1):
            for source, path, is_optical in (("optical", pair[0], True), ("sar", pair[1], False)):
                for name, value in bands(dwt, image_tensor(path, is_optical, args.device)).items():
                    accumulators[source][name].add(value)
            if index == 1 or index % 250 == 0:
                print(f"{index}/{len(pairs)}", flush=True)
    result = {source: {name: accumulator.result() for name, accumulator in values.items()} for source, values in accumulators.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def diagnose_scene(args, pairs):
    pair = next((pair for pair in pairs if pair[0].stem == args.scene_id), None)
    if pair is None:
        raise ValueError(f"Scene {args.scene_id} is not in the locked split")
    state = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    model = CSTFuseV3().to(args.device)
    model.load_state_dict(state["model"])
    model.eval()
    optical = image_tensor(pair[0], True, args.device)
    sar = image_tensor(pair[1], False, args.device)
    if args.structure_mask:
        mask_u8 = cv2.imread(str(args.structure_mask), cv2.IMREAD_GRAYSCALE)
        if mask_u8 is None or mask_u8.shape != sar.shape[-2:]:
            raise ValueError("Invalid structure mask")
        mask = torch.from_numpy(mask_u8 > 0).to(args.device).float()[None, None]
    else:
        mask = torch.zeros_like(sar)
    generator = FourStateGenerator(representation=args.sar_representation).to(args.device)
    states = generator(sar, mask, 1.0)
    with torch.inference_mode():
        outputs = {
            name: model(optical, value, clamp=False, return_details=True)
            for name, value in (("f00", states.s00), ("f10", states.s10), ("f01", states.s01), ("f11", states.s11))
        }
        null_error = model.verify_null_sar(optical)
        shifted = model(optical, torch.roll(sar, (1, 1), (-2, -1)), clamp=False)
    f00, f10, f01, f11 = (outputs[name].preclamp for name in ("f00", "f10", "f01", "f11"))
    rt0, rtn = f10 - f00, f11 - f01
    rn0 = f01 - f00
    eps = 1e-8
    structure_rms = states.structure_change.square().mean().sqrt()
    noise_input_rms = (states.s01 - states.s00).square().mean().sqrt()
    rt0_rms = rt0.square().mean().sqrt()
    rn0_rms = rn0.square().mean().sqrt()
    g_target = gradient_magnitude(states.structure_change) * mask
    g_response = gradient_magnitude(rt0) * mask
    target_norm = g_target / (g_target.square().sum().sqrt() + eps)
    response_norm = g_response / (g_response.square().sum().sqrt() + eps)
    rt0_masked, rtn_masked = rt0 * mask, rtn * mask
    jsr = torch.nn.functional.cosine_similarity(rt0_masked.flatten(), rtn_masked.flatten(), dim=0)
    threshold = g_response.mean() + g_response.std()
    predicted = g_response >= threshold
    truth = mask.bool()
    dice = 2 * (predicted & truth).sum() / ((predicted.sum() + truth.sum()).clamp_min(1))
    report = {
        "scene_id": args.scene_id,
        "null_sar_max_error": null_error,
        "residual_rms": {name: float(value.square().mean().sqrt()) for name, value in outputs["f00"].residuals.items()},
        "structure_response_rms": float((f10 - f00).square().mean().sqrt()),
        "noise_response_rms": float((f01 - f00).square().mean().sqrt()),
        "joint_structure_response_rms": float((f11 - f01).square().mean().sqrt()),
        "interaction_rms": float((f11 - f01 - f10 + f00).square().mean().sqrt()),
        "STR": float(rt0_rms / (structure_rms + eps)),
        "STE": float((target_norm - response_norm).abs().mean()),
        "NTR": float(rn0_rms / (noise_input_rms + eps)),
        "JSR": float(jsr),
        "DICE": float(dice),
        "shift_error": float((shifted - f00).abs().mean()),
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "diagnostics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, output in outputs.items():
        image = (output.preclamp[0, 0].clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
        cv2.imwrite(str(args.output_dir / f"{name}.png"), image)


def main():
    os.chdir(Path(__file__).resolve().parents[1])
    args = parser().parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but this interpreter has no CUDA support")
    splits, _ = manifest_pairs(args.data_root, args.split_manifest)
    if args.command == "calibrate":
        calibrate(args, splits["train"])
    else:
        diagnose_scene(args, [*splits["val"], *splits["test"]])


if __name__ == "__main__":
    main()
