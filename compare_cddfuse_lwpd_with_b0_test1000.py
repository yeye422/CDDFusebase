"""Rescore trained CDDFuse B0 and include it in the QXS test1000 comparison."""

import argparse
from itertools import combinations
import os
from pathlib import Path
from uuid import uuid4

from compare_cddfuse_lwpd_fullimage_test1000 import AMP, LABELS, fullimage_archives
from e2_frozen_mechanism_inputs import cached_report, publish
from run_e2_aspr_pilot import summarize, write_csv
from run_e2_drpr_pilot import register_many_safely
from run_e2_mcrl_pilot import pending
from run_qxs_reference_test1000 import (
    B0_ARCHIVE, DATA, METRICS, read_json, read_test_rows, score_saved, trained_b0_source, write_json,
)
from train_direct_fusion import sha256_file
from utils.dataset_os import manifest_pairs
from utils.fusion_metrics import FusionEvaluator


OUTPUT = AMP.parent / "test1000_four_arm_comparison_v1"
GROUP = "QXS-CDDFUSE-LWPD-FULLIMAGE-AMP-B0-ANCHOR-ARCHIVES-TEST1000-V1"
METHODS = {
    "b0": "原版 CDDFuse B0（IVF 初始化，8,000 对）",
    "lwpd": LABELS["lwpd"],
    "optical_base": "LWPD-E2 光学 Base 锚定版（8,000 对）",
    "control": "原版 CDDFuse（从头训练，1,024 对）",
}


def inputs():
    ids, results, meta = fullimage_archives()
    source = trained_b0_source(ids, meta["split_manifest_sha256"])
    checkpoint = Path(source["checkpoint"]).resolve().relative_to(Path.cwd())
    config_path = checkpoint.with_name("config.json")
    config = read_json(config_path)
    if (config["train_pairs"], config["val_pairs"], config["held_out_test_pairs"]) != (8000, 1000, 1000):
        raise ValueError("Unexpected training split counts for B0")
    if sha256_file(Path(config["split_manifest"])) != meta["split_manifest_sha256"]:
        raise ValueError("B0 training and test archives use different split manifests")
    meta["archives"]["b0"] = dict(
        checkpoint=checkpoint.as_posix(), checkpoint_sha256=source["checkpoint_sha256"],
        config=config_path.as_posix(), config_sha256=sha256_file(config_path),
        image_archive=B0_ARCHIVE.as_posix(), training_pairs=config["train_pairs"],
        training_initialization=Path(config["init_checkpoint"]).as_posix(),
    )
    meta["archive_metadata_sha256"][source["source_metadata"]] = source["source_metadata_sha256"]
    pairs = manifest_pairs(DATA, Path(meta["split_manifest"]))[0]["test"]
    if [(optical.stem, sar.stem) for optical, sar in pairs] != [(scene, scene) for scene in ids]:
        raise ValueError("Source image pairs differ from the comparison cohort")
    return ids, pairs, source, results, meta


def report(work, ids, pairs, source, results):
    for arm in METHODS:
        (work / arm).mkdir()
    score_saved(source, pairs, work / "b0", evaluator=FusionEvaluator)
    rows = read_test_rows(work / "b0/metrics.csv", ids)[:-2]
    results["b0"] = [(tuple(float(row[name]) for name in METRICS), (), ()) for row in rows]
    ordered = {arm: results[arm] for arm in METHODS}
    summary = summarize(work, ids, ordered, list(combinations(METHODS, 2)), diagnostic_fields=(), source_metrics=())
    write_json(work / "registry_metrics.json", summary)

    excluded = read_json(work / "excluded_scene_ids.json")
    stats = {arm: read_test_rows(work / arm / "metrics.csv", ids)[-2:] for arm in METHODS}
    write_csv(work / "comparison.csv", ("metric", "common_count", *(f"{arm}_{stat}" for arm in METHODS
              for stat in ("mean", "std"))), (
        (name, len(ids) - len(excluded[name]), *(row[name] for arm in METHODS for row in stats[arm]))
        for name in METRICS
    ))


def register(meta):
    summary = OUTPUT / "registry_metrics.json"
    ids = meta["scene_ids"]
    entries = []
    for arm, metrics in read_json(summary).items():
        source = meta["archives"][arm]
        entries.append(dict(
            id=f"{GROUP}-{arm}", comparable_group=GROUP, method=METHODS[arm], task="fusion",
            status="archived_test_comparison", dataset="QXS-SAROPT", split="test", offset=0,
            sample_count=len(ids), selected_scene_ids=ids, split_manifest=meta["split_manifest"],
            split_manifest_sha256=meta["split_manifest_sha256"], checkpoint=source["checkpoint"],
            checkpoint_sha256=source["checkpoint_sha256"], metadata_path=(OUTPUT / "run_metadata.json").as_posix(),
            metric_profile=meta["metric_profile"], output_policy=meta["output_policy"],
            result_dir=(OUTPUT / arm).as_posix(), raw_metrics=(OUTPUT / arm / "metrics.csv").as_posix(), metrics=metrics,
            notes=f"训练图对 {source['training_pairs']}，原始图像见 {source['image_archive']}。",
            metric_source=dict(type="json_paths", path=summary.as_posix(), paths={key: [arm, key] for key in metrics}),
        ))
    register_many_safely(entries)


def main():
    os.chdir(Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Score and aggregate one scene without publishing")
    args = parser.parse_args()
    ids, pairs, source, results, meta = inputs()
    if args.smoke:
        work = Path("tmp") / f"cddfuse_lwpd_b0_smoke_{uuid4().hex}"
        work.mkdir(parents=True)
        report(work, ids[:1], pairs[:1], source, {arm: rows[:1] for arm, rows in results.items()})
        print((work / "comparison.csv").resolve(), flush=True)
        return
    if not cached_report(OUTPUT, meta):
        work = pending(OUTPUT)
        report(work, ids, pairs, source, results)
        publish(OUTPUT, work, meta, (Path(__file__).name, "compare_cddfuse_lwpd_fullimage_test1000.py",
                                    "compare_cddfuse_lwpd_anchor_test1000.py", "run_e2_aspr_pilot.py",
                                    "run_qxs_reference_test1000.py", *meta["metric_source_sha256"]), ids)
    register(read_json(OUTPUT / "run_metadata.json"))
    print((OUTPUT / "comparison.csv").resolve(), flush=True)


if __name__ == "__main__":
    main()
