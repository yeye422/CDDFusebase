"""Recompute paired metrics from the three verified QXS test1000 archives."""

import os
from pathlib import Path

import numpy as np

from e2_frozen_mechanism_inputs import cached_report, publish
from run_e2_aspr_pilot import summarize, write_csv
from run_e2_drpr_pilot import register_many_safely
from run_e2_mcrl_pilot import pending
from run_qxs_reference_test1000 import MANIFEST, METRICS, read_json, read_test_rows, write_json
from train_direct_fusion import sha256_file
from utils.fusion_metrics import DEFAULT_PROFILE


ABLATION = Path("test_result/cddfuse_lwpd_replacement_v1/test1000")
ANCHOR = Path("test_result/tr0_v1_train8000/seed42/test1000-c01-clamp-comparison-v1/lwpd_e2_scratch")
OUTPUT = ABLATION.parent / "test1000_three_arm_comparison_v1"
GROUP = "QXS-CDDFUSE-LWPD-ANCHOR-ARCHIVES-TEST1000-V1"
METHODS = {"control": "原版 CDDFuse（从头训练）", "lwpd": "CDDFuse＋仅替换 LWPD-E2 分解",
           "optical_base": "LWPD-E2 光学 Base 锚定版"}
CONTRASTS = (("control", "lwpd"), ("control", "optical_base"), ("lwpd", "optical_base"))


def archives():
    pilot_meta, anchor_meta = ABLATION / "run_metadata.json", ANCHOR / "reference_metadata.json"
    pilot, anchor = read_json(pilot_meta), read_json(anchor_meta)
    ids = read_json(MANIFEST)["splits"]["test"]
    split_hash = sha256_file(MANIFEST)
    protocol = dict(split="test", split_manifest_sha256=split_hash, metric_profile=DEFAULT_PROFILE,
                    output_policy="clamp_then_uint8", scene_ids=ids)
    if len(ids) != 1000 or any(meta[key] != value for meta in (pilot, anchor) for key, value in protocol.items()):
        raise ValueError("Archives disagree on the test cohort or metric protocol")
    for meta in (pilot, anchor):
        if sha256_file(Path(meta["split_manifest"])) != split_hash:
            raise ValueError("Archived test manifest changed")
    score_hashes = {"utils/reference_metrics.py": anchor["evaluator_sha256"],
                    "utils/Evaluator.py": anchor["fmi_evaluator_sha256"],
                    "utils/fusion_metrics.py": pilot["source_sha256"]["utils/fusion_metrics.py"]}
    if any(pilot["source_sha256"].get(file) != h or sha256_file(Path(file)) != h for file, h in score_hashes.items()):
        raise ValueError("Archives disagree on the metric implementation")

    records = {arm: dict(pilot["checkpoints"][arm], metrics=(ABLATION / arm / "metrics.csv").as_posix(),
                         metrics_sha256=pilot["artifact_sha256"][f"{arm}/metrics.csv"], training_pairs=1024)
               for arm in ("control", "lwpd")}
    checkpoint = Path(anchor["checkpoint"]).resolve()
    config = checkpoint.parent / "config.json"
    training = read_json(config)
    training_splits = read_json(Path(training["split_manifest"]))["splits"]
    if (training["variant"] != "lwpd_e2_base_anchor_v1" or training["train_limit"] != 0
            or len(training_splits["train"]) != 8000 or set(ids).intersection(training_splits["train"])):
        raise ValueError("Unexpected optical-Base training protocol")
    records["optical_base"] = dict(checkpoint=checkpoint.relative_to(Path.cwd()).as_posix(),
                                  checkpoint_sha256=anchor["checkpoint_sha256"], config=config.as_posix(), config_sha256=sha256_file(config),
                                  metrics=(ANCHOR / "metrics.csv").as_posix(), metrics_sha256=anchor["source_metrics_sha256"],
                                  training_pairs=8000)
    results = {}
    for arm, row in records.items():
        for field in ("checkpoint", "config", "metrics"):
            if sha256_file(Path(row[field])) != row[f"{field}_sha256"]:
                raise ValueError(f"Archived {arm} {field} changed")
        results[arm] = [(tuple(float(r[name]) if r[name] else float("nan") for name in METRICS), (), ())
                        for r in read_test_rows(Path(row["metrics"]), ids)[:-2]]
    meta = dict(protocol, split_manifest=MANIFEST.as_posix(), archive_comparison=True, archives=records,
                archive_metadata_sha256={path.as_posix(): sha256_file(path) for path in (pilot_meta, anchor_meta)},
                metric_source_sha256=score_hashes)
    return ids, results, meta


def register(meta):
    summary = OUTPUT / "registry_metrics.json"
    ids = meta["scene_ids"]
    register_many_safely([dict(
        id=f"{GROUP}-{arm}", comparable_group=GROUP, method=METHODS[arm], task="fusion", status="archived_test_comparison",
        dataset="QXS-SAROPT", split="test", offset=0, sample_count=len(ids), selected_scene_ids=ids,
        split_manifest=meta["split_manifest"], split_manifest_sha256=meta["split_manifest_sha256"],
        checkpoint=meta["archives"][arm]["checkpoint"], checkpoint_sha256=meta["archives"][arm]["checkpoint_sha256"],
        metadata_path=(OUTPUT / "run_metadata.json").as_posix(), metric_profile=DEFAULT_PROFILE, output_policy=meta["output_policy"],
        result_dir=(OUTPUT / arm).as_posix(), raw_metrics=(OUTPUT / arm / "metrics.csv").as_posix(), metrics=metrics,
        notes=f"Archived test images. Training pairs: {meta['archives'][arm]['training_pairs']}.",
        metric_source=dict(type="json_paths", path=summary.as_posix(), paths={key: [arm, key] for key in metrics}),
    ) for arm, metrics in read_json(summary).items()])


def main():
    os.chdir(Path(__file__).resolve().parent)
    ids, results, meta = archives()
    if not cached_report(OUTPUT, meta):
        work = pending(OUTPUT)
        for arm in results:
            (work / arm).mkdir()
        metrics = summarize(work, ids, results, CONTRASTS, diagnostic_fields=(), source_metrics=())
        write_json(work / "registry_metrics.json", metrics)
        values = {arm: np.asarray([row[0] for row in rows]) for arm, rows in results.items()}
        common = np.isfinite(list(values.values())).all(axis=0)
        write_csv(work / "comparison.csv", ("metric", "common_count", *METHODS), (
            (name, int(keep.sum()), *(metrics[arm].get(name) for arm in METHODS))
            for name, keep in zip(METRICS, common.T)
        ))
        publish(OUTPUT, work, meta, (Path(__file__).name, "run_e2_aspr_pilot.py", "run_qxs_reference_test1000.py"), ids)
    register(read_json(OUTPUT / "run_metadata.json"))
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
