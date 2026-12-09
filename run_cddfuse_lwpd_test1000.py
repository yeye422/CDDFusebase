"""Evaluate the matched CDDFuse decomposition ablation on the held-out QXS test split."""

import argparse
import os
from pathlib import Path, WindowsPath

import torch

import build_five_method_test1000_comparison as five_methods
from e2_frozen_mechanism_inputs import cached_report, publish
from run_cddfuse_lwpd_ablation import MANIFEST as PILOT_MANIFEST, METHODS, NAME, SOURCES as ABLATION_SOURCES, checkpoint_info
from run_dcfd_frozen import device_identity, quantize, source_pair
from run_e2_aspr_pilot import summarize
from run_e2_drpr_pilot import register_many_safely
from run_e2_gradient_weight_pilot import PAIR_FIELDS
from run_e2_iccr_screen import score
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import pending
from run_e2_reverse_readout_test1000 import KINDS, write_images
from run_qxs_reference_test1000 import DATA, MANIFEST, read_json, verify_images, write_json
from train_direct_fusion import sha256_file
import test_OS
from utils.dataset_os import manifest_pairs, validate_manifest_splits
from utils.fusion_metrics import DEFAULT_PROFILE


OUTPUT = Path("test_result") / NAME / "test1000"
GROUP = "QXS-CDDFUSE-LWPD-REPLACEMENT-V1-TEST1000"
SOURCES = (Path(__file__).name, "run_e2_reverse_readout_test1000.py", "build_five_method_test1000_comparison.py", *ABLATION_SOURCES)


def test_pairs():
    split, manifest = manifest_pairs(DATA, MANIFEST)
    ids = [pair[0].stem for pair in split["test"]]
    pilot = read_json(PILOT_MANIFEST)
    validate_manifest_splits(pilot)
    development = set(pilot["splits"]["train"]) | set(pilot["splits"]["val"])
    if (len(ids) != 1000 or ids != manifest["splits"]["test"]
            or pilot["source_manifest_sha256"] != sha256_file(MANIFEST)
            or development.intersection(ids)):
        raise ValueError("Unexpected test1000 cohort or overlap with the matched training and validation split")
    return ids, split["test"], split["val"]


@torch.inference_mode()
def evaluate(record, pairs, device, output=None):
    with torch.serialization.safe_globals([WindowsPath]):
        models, variant = test_OS.load_variant_models(Path(record["checkpoint"]), device.type)
    if output is not None:
        for kind in KINDS:
            (output / kind).mkdir(parents=True)
    results = []
    for index, pair in enumerate(pairs, 1):
        optical, sar, ycc, tensors = source_pair(pair, device)
        fused, _ = test_OS.forward_variant(models, variant, *tensors)
        image = quantize(fused)
        results.append(score(image, ycc[..., 0], sar))
        if output is not None:
            write_images(output, pair[0].stem, image, optical, sar, ycc)
        if index == 1 or index % 50 == 0:
            print(f"{variant}: {index}/{len(pairs)}", flush=True)
    if output is not None:
        for kind in KINDS:
            verify_images(output / kind, [pair[0].stem for pair in pairs])
    return results


def register(record):
    summary = OUTPUT / "registry_metrics.json"
    register_many_safely([dict(
        id=f"{GROUP}-{arm}", comparable_group=GROUP, method=METHODS[arm], task="fusion", status="reference_candidate_test",
        dataset="QXS-SAROPT", split="test", offset=0, sample_count=len(record["scene_ids"]), selected_scene_ids=record["scene_ids"],
        split_manifest=record["split_manifest"], split_manifest_sha256=record["split_manifest_sha256"],
        checkpoint=record["checkpoints"][arm]["checkpoint"], checkpoint_sha256=record["checkpoints"][arm]["checkpoint_sha256"],
        metadata_path=(OUTPUT / "run_metadata.json").as_posix(), metric_profile=DEFAULT_PROFILE,
        output_policy=record["output_policy"], result_dir=(OUTPUT / arm).as_posix(), raw_metrics=(OUTPUT / arm / "metrics.csv").as_posix(),
        metrics=metrics, metric_source=dict(type="json_paths", path=summary.as_posix(), paths={key: [arm, key] for key in metrics}),
    ) for arm, metrics in read_json(summary).items()])
    five_methods.main()


def main():
    os.chdir(Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--smoke", action="store_true", help="Check both trained checkpoints on one validation scene")
    args = parser.parse_args()
    device = cuda_device(args.device)
    ids, pairs, validation = test_pairs()
    checkpoints = {arm: checkpoint_info(arm) for arm in METHODS}
    if args.smoke:
        for record in checkpoints.values():
            results = evaluate(record, validation[:1], device)
            if len(results[0][0]) != 14:
                raise ValueError("Expected 14 fusion metrics")
        return
    protocol = dict(checkpoints=checkpoints, split="test", split_manifest=MANIFEST.as_posix(),
                    split_manifest_sha256=sha256_file(MANIFEST), training_manifest=PILOT_MANIFEST.as_posix(),
                    training_manifest_sha256=sha256_file(PILOT_MANIFEST), metric_profile=DEFAULT_PROFILE,
                    output_policy="clamp_then_uint8", inference_precision="fp32_no_tf32", device=device_identity(device))
    if not cached_report(OUTPUT, protocol):
        work = pending(OUTPUT)
        results = {arm: evaluate(record, pairs, device, work / arm) for arm, record in checkpoints.items()}
        summary = summarize(work, ids, results, [("control", "lwpd")], diagnostic_fields=(), source_metrics=PAIR_FIELDS)
        write_json(work / "registry_metrics.json", summary)
        publish(OUTPUT, work, protocol, SOURCES, ids)
    register(read_json(OUTPUT / "run_metadata.json"))
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
