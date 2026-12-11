"""Score the completed A1/A2 P0 probes on the locked QXS RGB→Y paper test1000."""

import argparse
from itertools import combinations
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

import build_five_method_test1000_comparison as five_methods
from rescore_qxs_test1000_rgb_paper import MATCHED_ARCHIVES, MATCHED_OUTPUT, POLICY, rgb_y
from run_dcfd_frozen import device_identity, quantize, source_pair
from run_e2_aspr_pilot import summarize, write_csv
from run_e2_drpr_pilot import register_many_safely
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import pending
from run_e2_reverse_readout_test1000 import KINDS, write_images
from run_lwpd_e3a import FORMAT, backbone, make_adapter, predict, source_hashes
from run_qxs_reference_test1000 import DATA, MANIFEST, read_json, read_test_rows, verify_images, write_json
from run_lwpd_structure_ab_full import paths, verify_eval, verify_training
from train_OS import sha256_file
from utils.Evaluator import PaperEvaluator
from utils.dataset_os import manifest_pairs


ARMS = ("bg-a1", "bg-a2")
METRICS = PaperEvaluator.METRIC_NAMES
NAME = "full8000_e016_seed42_v1_p0_test1000_rgb_paper_v1"
OUTPUT = Path("test_result/lwpd_structure_ab_full_v1") / NAME


def inputs():
    _, _, validation = paths("p0", 16, 42)
    record = read_json(validation / "run_metadata.json")
    parent = record["parent"]
    checkpoints = {arm: Path(record["cases"][f"{arm}_learned"]["checkpoint"]) for arm in ARMS}
    baseline_meta = read_json(MATCHED_OUTPUT / "run_metadata.json")
    full, manifest = manifest_pairs(DATA, MANIFEST)
    ids = [optical.stem for optical, _ in full["test"]]
    val_by_id = {optical.stem: (optical, sar) for optical, sar in full["val"]}
    manifest_hash = sha256_file(MANIFEST)
    if (len(ids) != 1000 or ids != manifest["splits"]["test"]
        or len(full["train"]) != 8000 or len(record["scene_ids"]) != 64
        or not set(record["scene_ids"]) <= set(val_by_id)
        or baseline_meta["scene_ids"] != ids or baseline_meta["split_manifest_sha256"] != manifest_hash
        or baseline_meta["metric_profile"] != "paper" or baseline_meta["output_policy"] != POLICY
        or baseline_meta["checkpoints"]["lwpd"] != parent
        or sha256_file(Path(parent["checkpoint"])) != parent["checkpoint_sha256"]):
        raise ValueError("Expected the matched E2 RGB-paper test archive and the frozen P0 parent")
    expected = dict(scene_ids=record["scene_ids"], split_manifest_sha256=record["split_manifest_sha256"],
                    checkpoints={"lwpd": parent}, training_manifest_sha256=manifest_hash)
    protocol = [verify_training(path.parent, arm, path, expected, 16, 42)
                for arm, path in checkpoints.items()]
    if protocol[0] != protocol[1]:
        raise ValueError("P0 training protocols differ")
    verify_eval(validation, [checkpoints[arm] for arm in ARMS], ARMS, expected)
    baseline_rgb = MATCHED_ARCHIVES["lwpd"]
    if Path(baseline_meta["rgb_archives"]["lwpd"]) != baseline_rgb:
        raise ValueError("Unexpected archived E2 image folder")
    for kind in KINDS:
        verify_images(baseline_rgb.parent / kind, ids)
    baseline_csv = MATCHED_OUTPUT / "lwpd" / "metrics.csv"
    scores = [vector(row) for row in read_test_rows(baseline_csv, ids)[:-2]]
    meta = dict(
        dataset="QXS-SAROPT", split="test", offset=0, scene_ids=ids, split_manifest=MANIFEST.as_posix(),
        split_manifest_sha256=manifest_hash, metric_profile="paper", output_policy=POLICY,
        inference_precision="fp32_no_tf32", validation_metadata=(validation / "run_metadata.json").as_posix(),
        validation_metadata_sha256=sha256_file(validation / "run_metadata.json"),
        baseline_scores=baseline_csv.as_posix(), baseline_scores_sha256=sha256_file(baseline_csv),
        baseline_images={kind: (baseline_rgb.parent / kind).as_posix() for kind in KINDS},
        checkpoints=dict(e2=parent, **{
            arm: dict(checkpoint=path.as_posix(), checkpoint_sha256=sha256_file(path))
            for arm, path in checkpoints.items()
        }),
    )
    return validation, full["test"], [val_by_id[scene] for scene in record["scene_ids"]], scores, meta


def vector(row):
    return np.asarray([float(row[name]) if row[name] else np.nan for name in METRICS])


def vector_from_rgb(path, ycc, sar):
    return PaperEvaluator.metric_vector(rgb_y(path), ycc[:, :, 0], sar)


@torch.inference_mode()
def score_probes(pairs, work, models, adapters, device):
    result = {arm: [] for arm in adapters}
    for arm in adapters:
        for kind in KINDS:
            (work / arm / kind).mkdir(parents=True)
    for i, pair in enumerate(pairs, 1):
        scene = pair[0].stem
        optical, sar, ycc, (o, s) = source_pair(pair, device)
        for arm, adapter in adapters.items():
            output, _, _, _ = predict(models, adapter, o, s, s > 0)
            folder = work / arm
            write_images(folder, scene, quantize(output), optical, sar, ycc)
            result[arm].append(vector_from_rgb(folder / "rgb" / f"{scene}.png", ycc, sar))
        if i == 1 or i % 50 == 0 or i == len(pairs):
            print(f"P0 RGB→Y score {i}/{len(pairs)}", flush=True)
    for arm in adapters:
        for kind in KINDS:
            verify_images(work / arm / kind, [pair[0].stem for pair in pairs])
    return result


def register(output, meta, means):
    summary = output / "registry_metrics.json"
    group = f"QXS-LWPD-STRUCTURE-P0-RGB-PAPER-TEST1000-{output.name}"
    ids = meta["scene_ids"]
    register_many_safely([
        dict(id=f"{group}-{arm}", comparable_group=group, method=arm,
             task="fusion", status="archived_test_comparison" if arm == "e2" else "formal_test_complete",
             dataset=meta["dataset"], split="test", offset=0, sample_count=len(ids), selected_scene_ids=ids,
             split_manifest=meta["split_manifest"], split_manifest_sha256=meta["split_manifest_sha256"],
             **meta["checkpoints"][arm], metric_profile="paper", output_policy=POLICY,
             metadata_path=(output / "run_metadata.json").as_posix(), result_dir=(output / arm).as_posix(),
             raw_metrics=(output / arm / "metrics.csv").as_posix(), metrics=values,
             metric_source=dict(type="json_paths", path=summary.as_posix(),
                                paths={metric: [arm, metric] for metric in values}))
        for arm, values in means.items()
    ])
    # Refresh the independent historical five-method table in its original score group.
    five_methods.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    parser.add_argument("--metric-profile", choices=["paper"], default="paper")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--smoke", action="store_true", help="Check RGB pipeline on one archived val64 scene")
    args = parser.parse_args()
    validation, pairs, val, baseline, meta = inputs()
    device = cuda_device(args.device)
    models = backbone(meta["checkpoints"]["e2"], device)
    adapters = {}
    for arm in ARMS:
        state = torch.load(meta["checkpoints"][arm]["checkpoint"], map_location="cpu", weights_only=True)
        if (state["format"], state["arm"], state["epoch"], state["epoch_complete"], state["parent"]) != (
            FORMAT, arm, 16, True, meta["checkpoints"]["e2"]
        ):
            raise ValueError(f"Unexpected Stage A checkpoint for {arm}")
        adapter = make_adapter(arm, device).eval()
        adapter.load_state_dict(state["stage_a"], strict=True)
        adapters[arm] = adapter
    if args.smoke:
        destination = Path("tmp") / f"lwpd_p0_rgb_smoke_{uuid4().hex}"
        first = val[0][0].stem
        ids = [pair[0].stem for pair in val]
        results = score_probes(val[:1], destination, models, adapters, device)
        for arm, rows in results.items():
            archived = read_test_rows(validation / f"{arm}_learned" / "metrics.csv", ids)[0]
            np.testing.assert_allclose(rows[0], vector(archived), rtol=0, atol=1e-10, equal_nan=True)
        print(f"{first}: all 14 P0 RGB-paper metrics agree with val64, gray/RGB/preview saved in {destination}.")
        return
    work = pending(args.output_dir)
    results = {"e2": baseline, **score_probes(pairs, work, models, adapters, device)}
    (work / "e2").mkdir()
    ids = meta["scene_ids"]
    means = summarize(work, ids, {arm: [(value, (), ()) for value in rows] for arm, rows in results.items()},
                      list(combinations(results, 2)), diagnostic_fields=(), source_metrics=())
    write_json(work / "registry_metrics.json", means)
    excluded = read_json(work / "excluded_scene_ids.json")
    aggregates = {arm: read_test_rows(work / arm / "metrics.csv", ids)[-2:] for arm in results}
    write_csv(work / "comparison.csv", ("metric", "common_count",
              *(f"{arm}_{stat}" for arm in results for stat in ("mean", "std"))), (
        (metric, len(ids)-len(excluded[metric]),
         *(row[metric] for arm in results for row in aggregates[arm])) for metric in METRICS
    ))
    write_json(work / "run_metadata.json", dict(meta, device=device_identity(device), source_sha256=source_hashes(),
                                              evaluator_script_sha256=sha256_file(Path(__file__))))
    work.rename(args.output_dir)
    register(args.output_dir, meta, means)
    print(args.output_dir / "comparison.csv")


if __name__ == "__main__":
    main()
