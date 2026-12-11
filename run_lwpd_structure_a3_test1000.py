"""Score a completed A3 probe on the locked RGB-paper test1000."""

import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

import build_five_method_test1000_comparison as five_methods
from rescore_qxs_test1000_rgb_paper import MATCHED_ARCHIVES, MATCHED_OUTPUT, POLICY
from run_dcfd_frozen import device_identity
from run_e2_aspr_pilot import summarize, write_csv
from run_e2_drpr_pilot import register_many_safely
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import pending
from run_e2_reverse_readout_test1000 import KINDS
from run_lwpd_e3a import FORMAT, backbone, make_adapter, source_hashes, structure_spec
from run_lwpd_structure_ab_full import verify_training
from run_lwpd_structure_p0_test1000 import METRICS, OUTPUT as P0, score_probes, vector
from run_qxs_reference_test1000 import DATA, MANIFEST, read_json, read_test_rows, verify_images, write_json
from train_OS import sha256_file
from utils.dataset_os import manifest_pairs


PILOT = "pilot1024_seed42_2026-12-11T103112905347"
PILOT_CHECKPOINT = (Path("models/lwpd_structure_ab_v1") / PILOT / f"bg-a3_{PILOT}" / "epoch_001.pth")
ROOT = Path("test_result/lwpd_structure_ab_full_v1")


def load_case(checkpoint, scores, images, ids):
    for kind in KINDS:
        verify_images(images[kind], ids)
    return dict(checkpoint, archived_scores=scores.as_posix(), archived_scores_sha256=sha256_file(scores),
                images={kind: path.as_posix() for kind, path in images.items()},
                metrics=[vector(row) for row in read_test_rows(scores, ids)[:-2]])


def inputs(checkpoint):
    directory = checkpoint.parent
    train = read_json(directory / "run_metadata.json")
    parent = train["parent"]
    splits, manifest = manifest_pairs(DATA, MANIFEST)
    ids = manifest["splits"]["test"]
    digest = sha256_file(MANIFEST)
    book = read_json(MATCHED_OUTPUT / "run_metadata.json")
    if (len(ids) != 1000 or [o.stem for o, _ in splits["test"]] != ids
        or book["scene_ids"] != ids or book["split_manifest_sha256"] != digest
        or book["metric_profile"] != "paper" or book["output_policy"] != POLICY
        or book["checkpoints"]["lwpd"] != parent
        or sha256_file(Path(parent["checkpoint"])) != parent["checkpoint_sha256"]
        or train["format"] != FORMAT or train["arm"] != "bg-a3" or train["structure_spec"] != structure_spec("bg-a3")
        or (train["last_complete_checkpoint"], train["checkpoint"]) != (checkpoint.name, checkpoint.name)
        or train["checkpoint_sha256"] != sha256_file(checkpoint)
        or train["training_manifest_sha256"] != digest):
        raise ValueError("Expected completed A3 and its matched frozen E2 RGB-paper parent")
    train_manifest = directory / "train_manifest.json"
    train_ids = read_json(train_manifest)["splits"]["train"]
    if (sha256_file(train_manifest) != train["training_list_sha256"]
        or len(train_ids) != len(set(train_ids)) or not set(train_ids) <= set(manifest["splits"]["train"])):
        raise ValueError("A3 development list differs from its metadata or leaves the official training split")

    baseline_root = MATCHED_ARCHIVES["lwpd"].parent
    if Path(book["rgb_archives"]["lwpd"]) != baseline_root / "rgb":
        raise ValueError("Unexpected original E2 archive")
    cases = {"e2": load_case(parent, MATCHED_OUTPUT / "lwpd/metrics.csv",
                             {kind: baseline_root / kind for kind in KINDS}, ids)}
    if train["train_set"] == "full8000":
        if (len(train_ids), train["seed"], train["completed_epochs"]) != (8000, 42, 16):
            raise ValueError("The A1/A2 full-data comparison requires A3 train8000 / seed42 / epoch16")
        protocol = dict(training_manifest_sha256=digest, checkpoints={"lwpd": parent})
        a3_settings = verify_training(directory, "bg-a3", checkpoint, protocol, 16, 42)
        p0 = read_json(P0 / "run_metadata.json")
        if (p0["scene_ids"], p0["split_manifest_sha256"], p0["metric_profile"], p0["output_policy"],
            p0["checkpoints"]["e2"]) != (ids, digest, "paper", POLICY, parent):
            raise ValueError("Existing P0 test archive uses a different group")
        for arm in ("bg-a1", "bg-a2"):
            checked = p0["checkpoints"][arm]
            path = Path(checked["checkpoint"])
            if sha256_file(path) != checked["checkpoint_sha256"]:
                raise ValueError(f"Archived P0 checkpoint changed: {path}")
            if verify_training(path.parent, arm, path, protocol, 16, 42) != a3_settings:
                raise ValueError(f"Training protocols differ: A3 and {arm}")
            cases[arm] = load_case(checked, P0 / arm / "metrics.csv",
                                   {kind: P0 / arm / kind for kind in KINDS}, ids)
    elif train["train_set"] == "pilot1024":
        if (len(train_ids), train["train_pairs"], train["completed_epochs"]) != (1024, 1024, 1):
            raise ValueError("Expected the completed one-epoch A3 pilot1024")
        with (directory / "history.csv").open(newline="", encoding="utf-8-sig") as handle:
            history = list(csv.DictReader(handle))
        if len(history) != 1 or (history[0]["epoch_complete"], history[0]["samples_seen"]) != ("1", "1024"):
            raise ValueError("A3 pilot history is incomplete")
    else:
        raise ValueError(f"Unsupported training set: {train['train_set']}")
    tag = f"{train['train_set']}_e{train['completed_epochs']:03d}_seed{train['seed']}_a3_test1000_rgb_paper_v1"
    return splits["test"], ids, train, cases, ROOT / tag


def register(output, ids, meta, means):
    group = f"QXS-LWPD-A3-RGB-PAPER-TEST1000-{output.name}"
    summary = output / "registry_metrics.json"
    register_many_safely([
        dict(id=f"{group}-{arm}", comparable_group=group, method=arm, task="fusion",
             status="formal_test_complete" if arm == "bg-a3" else "archived_test_comparison",
             dataset="QXS-SAROPT", split="test", offset=0, sample_count=len(ids), selected_scene_ids=ids,
             split_manifest=MANIFEST.as_posix(), split_manifest_sha256=meta["split_manifest_sha256"],
             checkpoint=meta["cases"][arm]["checkpoint"], checkpoint_sha256=meta["cases"][arm]["checkpoint_sha256"],
             metric_profile="paper", output_policy=POLICY,
             metadata_path=(output / "run_metadata.json").as_posix(), result_dir=(output / arm).as_posix(),
             raw_metrics=(output / arm / "metrics.csv").as_posix(), metrics=values,
             metric_source=dict(type="json_paths", path=summary.as_posix(),
                                paths={metric: [arm, metric] for metric in values}))
        for arm, values in means.items()
    ])
    five_methods.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=PILOT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    parser.add_argument("--metric-profile", choices=["paper"], default="paper")
    parser.add_argument("--plan", action="store_true", help="Validate metadata and describe the comparison without inference")
    args = parser.parse_args()
    pairs, ids, train, archived, default = inputs(args.checkpoint)
    output = args.output_dir or default
    print(f"Budget: {train['train_set']}; methods: {', '.join((*archived, 'bg-a3'))}; output: {output}", flush=True)
    if args.plan:
        return
    work = pending(output)
    device = cuda_device(args.device)
    models = backbone(train["parent"], device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if (state["format"], state["arm"], state["epoch"], state["epoch_complete"], state["parent"]) != (
        FORMAT, "bg-a3", train["completed_epochs"], True, train["parent"]
    ):
        raise ValueError("A3 checkpoint contents differ from completed training metadata")
    adapter = make_adapter("bg-a3", device).eval()
    adapter.load_state_dict(state["stage_a"], strict=True)
    scores = {arm: info["metrics"] for arm, info in archived.items()}
    scores.update(score_probes(pairs, work, models, {"bg-a3": adapter}, device))
    for arm in archived:
        (work / arm).mkdir()
    means = summarize(work, ids, {arm: [(row, (), ()) for row in rows] for arm, rows in scores.items()},
                      list(combinations(scores, 2)), diagnostic_fields=(), source_metrics=())
    write_json(work / "registry_metrics.json", means)
    excluded = read_json(work / "excluded_scene_ids.json")
    summaries = {arm: read_test_rows(work / arm / "metrics.csv", ids)[-2:] for arm in scores}
    write_csv(work / "comparison.csv", ("metric", "common_count",
              *(f"{arm}_{stat}" for arm in scores for stat in ("mean", "std"))), (
        (metric, len(ids)-len(excluded[metric]),
         *(row[metric] for arm in scores for row in summaries[arm])) for metric in METRICS
    ))
    meta = dict(dataset="QXS-SAROPT", split="test", offset=0, scene_ids=ids,
                split_manifest=MANIFEST.as_posix(), split_manifest_sha256=sha256_file(MANIFEST),
                metric_profile="paper", output_policy=POLICY, inference_precision="fp32_no_tf32",
                a3_train_set=train["train_set"], a3_epochs=train["completed_epochs"], a3_seed=train["seed"],
                a3_training_metadata=(args.checkpoint.parent / "run_metadata.json").as_posix(),
                a3_training_metadata_sha256=sha256_file(args.checkpoint.parent / "run_metadata.json"),
                cases={**{arm: {k: v for k, v in info.items() if k != "metrics"} for arm, info in archived.items()},
                       "bg-a3": dict(checkpoint=args.checkpoint.as_posix(), checkpoint_sha256=sha256_file(args.checkpoint))},
                device=device_identity(device), source_sha256=source_hashes(),
                evaluator_script_sha256=sha256_file(Path(__file__)))
    write_json(work / "run_metadata.json", meta)
    work.rename(output)
    register(output, ids, meta, means)
    print(output / "comparison.csv")


if __name__ == "__main__":
    main()
