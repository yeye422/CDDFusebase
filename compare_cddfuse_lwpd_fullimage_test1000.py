"""Compare the full-image AMP replacement with the archived CDDFuse and optical-Base checkpoints."""

import os
from pathlib import Path

from compare_cddfuse_lwpd_anchor_test1000 import ABLATION, CONTRASTS, METHODS, archives
from e2_frozen_mechanism_inputs import cached_report, publish
from run_e2_aspr_pilot import summarize, write_csv
from run_e2_drpr_pilot import register_many_safely
from run_e2_mcrl_pilot import pending
from run_qxs_reference_test1000 import METRICS, read_json, read_test_rows, verify_images, write_json
from train_direct_fusion import sha256_file


AMP = Path("test_result/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/test1000")
ANCHOR_IMAGES = Path("test_result/qxs_reference_v2_candidate_test1000_v1/lwpd_e2_scratch")
OUTPUT = AMP.parent / "test1000_three_arm_comparison_v1"
GROUP = "QXS-CDDFUSE-LWPD-FULLIMAGE-AMP-ANCHOR-ARCHIVES-TEST1000-V1"
LABELS = dict(METHODS, lwpd="CDDFuse＋仅替换 LWPD-E2 分解（8,000 对整图 AMP）")


def fullimage_archives():
    ids, results, meta = archives()
    path = AMP / "run_metadata.json"
    amp = read_json(path)
    pilot = read_json(ABLATION / "run_metadata.json")
    for key in ("split", "scene_ids", "split_manifest_sha256", "metric_profile", "output_policy"):
        if amp[key] != meta[key]:
            raise ValueError(f"Full-image test archive differs on {key}")
    if (amp["inference_precision"] != pilot["inference_precision"]
            or sha256_file(Path(amp["split_manifest"])) != meta["split_manifest_sha256"]
            or any(amp["source_sha256"][file] != digest for file, digest in meta["metric_source_sha256"].items())):
        raise ValueError("Full-image test differs in inference precision, split manifest, or metric implementation")

    metrics = AMP / "lwpd/metrics.csv"
    record = {key: amp[key] for key in ("checkpoint", "checkpoint_sha256", "config", "config_sha256",
                                       "training_pairs", "training_geometry", "training_precision")}
    record.update(metrics=metrics.as_posix(), metrics_sha256=amp["artifact_sha256"]["lwpd/metrics.csv"])
    for key in ("checkpoint", "config", "metrics"):
        if sha256_file(Path(record[key])) != record[f"{key}_sha256"]:
            raise ValueError(f"Full-image archive {key} changed")
    config = read_json(Path(record["config"]))
    if (config["variant"] != "old_baseline_lwpd_e2" or config["init_checkpoint_sha256"] is not None
            or (config["train_pairs"], config["patch_size"], config["amp"], config["full_image"]) != (8000, 256, True, True)
            or (record["training_pairs"], record["training_geometry"], record["training_precision"])
            != (8000, "full_image_256", "amp_fp16_fp32_losses")):
        raise ValueError("Unexpected full-image checkpoint training protocol")

    meta["archives"]["lwpd"] = record
    meta["archive_metadata_sha256"][path.as_posix()] = sha256_file(path)
    anchor_images_path = ANCHOR_IMAGES / "run_metadata.json"
    anchor_images_meta = read_json(anchor_images_path)
    if (anchor_images_meta["checkpoint_sha256"] != meta["archives"]["optical_base"]["checkpoint_sha256"]
            or anchor_images_meta["selected_scene_ids"] != ids or anchor_images_meta["output_range_policy"] != "clamp"
            or anchor_images_meta["split_manifest_sha256"] != meta["split_manifest_sha256"]):
        raise ValueError("Optical-Base image archive differs from the scored outputs")
    meta["archive_metadata_sha256"][anchor_images_path.as_posix()] = sha256_file(anchor_images_path)
    for arm, directory in (("control", ABLATION / "control"), ("lwpd", AMP / "lwpd"),
                           ("optical_base", ANCHOR_IMAGES)):
        for kind in ("gray", "rgb", "preview"):
            verify_images(directory / kind, ids)
        meta["archives"][arm]["image_archive"] = directory.as_posix()
    results["lwpd"] = [(tuple(float(row[name]) if row[name] else float("nan") for name in METRICS), (), ())
                       for row in read_test_rows(metrics, ids)[:-2]]
    return ids, results, meta


def write_comparison(work, ids):
    excluded = read_json(work / "excluded_scene_ids.json")
    statistics = {arm: read_test_rows(work / arm / "metrics.csv", ids)[-2:] for arm in LABELS}
    write_csv(work / "comparison.csv", ("metric", "common_count", *(f"{arm}_{stat}" for arm in LABELS
              for stat in ("mean", "std"))), (
        (name, len(ids) - len(excluded[name]), *(row[name] for arm in LABELS for row in statistics[arm]))
        for name in METRICS
    ))


def register(meta):
    summary = OUTPUT / "registry_metrics.json"
    ids = meta["scene_ids"]
    entries = []
    for arm, metrics in read_json(summary).items():
        archive = meta["archives"][arm]
        entries.append(dict(
            id=f"{GROUP}-{arm}", comparable_group=GROUP, method=LABELS[arm], task="fusion",
            status="archived_test_comparison", dataset="QXS-SAROPT", split="test", offset=0,
            sample_count=len(ids), selected_scene_ids=ids, split_manifest=meta["split_manifest"],
            split_manifest_sha256=meta["split_manifest_sha256"], checkpoint=archive["checkpoint"],
            checkpoint_sha256=archive["checkpoint_sha256"], metadata_path=(OUTPUT / "run_metadata.json").as_posix(),
            metric_profile=meta["metric_profile"], output_policy=meta["output_policy"], result_dir=(OUTPUT / arm).as_posix(),
            raw_metrics=(OUTPUT / arm / "metrics.csv").as_posix(), metrics=metrics,
            notes=f"汇总已有逐图结果。训练图对 {archive['training_pairs']}，原始图像见 {archive['image_archive']}。",
            metric_source=dict(type="json_paths", path=summary.as_posix(), paths={key: [arm, key] for key in metrics}),
        ))
    register_many_safely(entries)


def main():
    os.chdir(Path(__file__).resolve().parent)
    ids, results, meta = fullimage_archives()
    if not cached_report(OUTPUT, meta):
        work = pending(OUTPUT)
        for arm in results:
            (work / arm).mkdir()
        metrics = summarize(work, ids, results, CONTRASTS, diagnostic_fields=(), source_metrics=())
        write_json(work / "registry_metrics.json", metrics)
        write_comparison(work, ids)
        publish(OUTPUT, work, meta, (Path(__file__).name, "compare_cddfuse_lwpd_anchor_test1000.py",
                                    "run_e2_aspr_pilot.py", "run_qxs_reference_test1000.py"), ids)
    register(read_json(OUTPUT / "run_metadata.json"))
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
