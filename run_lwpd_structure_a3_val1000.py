"""Evaluate completed A1/A2/A3 probes on the locked RGB-paper val1000."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from rescore_qxs_test1000_rgb_paper import POLICY, rgb_y
from cddfuse_lwpd_encoder import LWPD_REPLACEMENT_VARIANT
from run_dcfd_frozen import device_identity, quantize, source_pair
from run_e2_aspr_pilot import summarize, write_csv
from run_e2_drpr_pilot import register_many_safely
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import pending
from run_e2_reverse_readout_test1000 import KINDS, write_images
from run_lwpd_e3a import FORMAT, backbone, make_adapter, predict, source_hashes
from run_lwpd_structure_ab_full import verify_training
from run_qxs_reference_test1000 import DATA, MANIFEST, METRICS, read_json, read_test_rows, write_json
from test_OS import forward_variant
from train_OS import sha256_file
from utils.Evaluator import PaperEvaluator
from utils.dataset_os import manifest_pairs


ARMS = ("bg-a1", "bg-a2", "bg-a3")
TAG = "full8000_e016_seed42_v1"
MODEL_ROOT = Path("models/lwpd_structure_ab_full_v1") / TAG
OUTPUT = Path("test_result/lwpd_structure_ab_full_v1") / f"{TAG}_a3_val1000_rgb_paper_v1"


def checkpoint_path(arm):
    return MODEL_ROOT / f"{arm}_{TAG}" / "epoch_016.pth"


def vector_from_rgb(path, ycc, sar):
    return PaperEvaluator.metric_vector(rgb_y(path), ycc[:, :, 0], sar)


def inputs(a3_checkpoint, allow_missing_a3=False):
    full, manifest = manifest_pairs(DATA, MANIFEST)
    ids = [optical.stem for optical, _ in full["val"]]
    if len(ids) != 1000 or ids != manifest["splits"]["val"] or len(full["train"]) != 8000:
        raise ValueError("Expected the locked official train8000/val1000 manifest")
    checkpoints = {"bg-a1": checkpoint_path("bg-a1"), "bg-a2": checkpoint_path("bg-a2"),
                   "bg-a3": a3_checkpoint}
    parent = read_json(checkpoints["bg-a1"].parent / "run_metadata.json")["parent"]
    protocol = dict(training_manifest_sha256=sha256_file(MANIFEST), checkpoints={"lwpd": parent})
    present = {arm: path for arm, path in checkpoints.items() if path.is_file()}
    if not allow_missing_a3 and set(present) != set(checkpoints):
        raise FileNotFoundError(a3_checkpoint)
    if set(present) not in ({"bg-a1", "bg-a2"}, set(ARMS)):
        raise ValueError("A1/A2 must exist; only the planned A3 checkpoint may be absent")
    settings = [verify_training(path.parent, arm, path, protocol, 16, 42)
                for arm, path in present.items()]
    if any(item != settings[0] for item in settings[1:]):
        raise ValueError("A1/A2/A3 training protocols differ")
    if sha256_file(Path(parent["checkpoint"])) != parent["checkpoint_sha256"]:
        raise ValueError("Frozen E2 parent checkpoint changed")
    return full["val"], ids, parent, checkpoints


def load_adapters(checkpoints, parent, device):
    adapters = {}
    for arm, path in checkpoints.items():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (state["format"], state["arm"], state["epoch"], state["epoch_complete"], state["parent"]) != (
            FORMAT, arm, 16, True, parent
        ):
            raise ValueError(f"Unexpected completed checkpoint: {path}")
        adapter = make_adapter(arm, device).eval()
        adapter.load_state_dict(state["stage_a"], strict=True)
        adapters[arm] = adapter
    return adapters


@torch.inference_mode()
def score(pairs, work, models, adapters, device):
    cases = ("e2", *adapters)
    results = {case: [] for case in cases}
    for case in cases:
        for kind in KINDS:
            (work / case / kind).mkdir(parents=True)
    for index, pair in enumerate(pairs, 1):
        scene = pair[0].stem
        optical_u8, sar_u8, ycc, (optical, sar) = source_pair(pair, device)
        fused, _ = forward_variant(models, LWPD_REPLACEMENT_VARIANT, optical, sar)
        write_images(work / "e2", scene, quantize(fused), optical_u8, sar_u8, ycc)
        results["e2"].append(vector_from_rgb(work / "e2/rgb" / f"{scene}.png", ycc, sar_u8))
        for arm, adapter in adapters.items():
            fused, _, _, _ = predict(models, adapter, optical, sar, sar > 0)
            write_images(work / arm, scene, quantize(fused), optical_u8, sar_u8, ycc)
            results[arm].append(vector_from_rgb(work / arm / "rgb" / f"{scene}.png", ycc, sar_u8))
        if index == 1 or index % 50 == 0 or index == len(pairs):
            print(f"A3 val1000 RGB-paper {index}/{len(pairs)}", flush=True)
    return results


def register(output, ids, parent, checkpoints, means):
    group = f"QXS-LWPD-STRUCTURE-A3-RGB-PAPER-VAL1000-{output.name}"
    summary = output / "registry_metrics.json"
    records = []
    for arm, values in means.items():
        checked = parent if arm == "e2" else {
            "checkpoint": checkpoints[arm].as_posix(), "checkpoint_sha256": sha256_file(checkpoints[arm])}
        records.append(dict(
            id=f"{group}-{arm}", comparable_group=group, method=arm, task="fusion",
            status="validation_complete",
            dataset="QXS-SAROPT", split="val", offset=0, sample_count=len(ids), selected_scene_ids=ids,
            split_manifest=MANIFEST.as_posix(), split_manifest_sha256=sha256_file(MANIFEST), **checked,
            metric_profile="paper", output_policy=POLICY,
            metadata_path=(output / "run_metadata.json").as_posix(), result_dir=(output / arm).as_posix(),
            raw_metrics=(output / arm / "metrics.csv").as_posix(), metrics=values,
            metric_source=dict(type="json_paths", path=summary.as_posix(),
                               paths={metric: [arm, metric] for metric in values})))
    register_many_safely(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=checkpoint_path("bg-a3"))
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--metric-profile", choices=("paper",), default="paper")
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    pairs, ids, parent, checkpoints = inputs(args.checkpoint, allow_missing_a3=args.plan)
    print(f"Locked val1000; arms: e2, {', '.join(ARMS)}; output: {args.output_dir}")
    if args.plan:
        if not args.checkpoint.is_file():
            print(f"Pending training checkpoint: {args.checkpoint}")
        return
    device = cuda_device(args.device)
    models = backbone(parent, device)
    adapters = load_adapters(checkpoints, parent, device)
    work = pending(args.output_dir)
    results = score(pairs, work, models, adapters, device)
    means = summarize(work, ids, {arm: [(row, (), ()) for row in rows] for arm, rows in results.items()},
                      list(combinations(results, 2)), diagnostic_fields=(), source_metrics=())
    write_json(work / "registry_metrics.json", means)
    excluded = read_json(work / "excluded_scene_ids.json")
    summaries = {arm: read_test_rows(work / arm / "metrics.csv", ids)[-2:] for arm in results}
    write_csv(work / "comparison.csv", ("metric", "common_count",
              *(f"{arm}_{stat}" for arm in results for stat in ("mean", "std"))), (
        (metric, len(ids)-len(excluded[metric]),
         *(row[metric] for arm in results for row in summaries[arm])) for metric in METRICS
    ))
    write_json(work / "run_metadata.json", dict(
        dataset="QXS-SAROPT", split="val", offset=0, scene_ids=ids,
        split_manifest=MANIFEST.as_posix(), split_manifest_sha256=sha256_file(MANIFEST),
        metric_profile="paper", output_policy=POLICY, inference_precision="fp32_no_tf32",
        checkpoints=dict(e2=parent, **{arm: dict(checkpoint=path.as_posix(), checkpoint_sha256=sha256_file(path))
                                      for arm, path in checkpoints.items()}),
        device=device_identity(device), source_sha256=source_hashes(), evaluator_script_sha256=sha256_file(Path(__file__))))
    work.rename(args.output_dir)
    register(args.output_dir, ids, parent, checkpoints, means)
    print(args.output_dir / "comparison.csv")


if __name__ == "__main__":
    main()
