"""Compare four saved QXS test1000 outputs with the original B0 paper evaluator."""

import argparse
from itertools import combinations
import os
from pathlib import Path
from uuid import uuid4

import numpy as np

from compare_cddfuse_lwpd_with_b0_test1000 import METHODS, inputs
from compare_cddfuse_lwpd_fullimage_test1000 import AMP
from e2_frozen_mechanism_inputs import cached_report, publish
from run_e2_aspr_pilot import summarize, write_csv
from run_e2_drpr_pilot import register_many_safely
from run_e2_mcrl_pilot import pending
from run_qxs_reference_test1000 import METRICS, read_json, read_test_rows, score_saved, write_json
from train_direct_fusion import sha256_file
from utils.Evaluator import PaperEvaluator


OUTPUT = AMP.parent / "test1000_four_arm_paper_v1"
GROUP = "QXS-CDDFUSE-LWPD-FULLIMAGE-AMP-B0-ANCHOR-ARCHIVES-TEST1000-PAPER-V1"
PROFILE = "paper"
SOURCES = (Path(__file__).name, "compare_cddfuse_lwpd_with_b0_test1000.py",
           "compare_cddfuse_lwpd_fullimage_test1000.py", "compare_cddfuse_lwpd_anchor_test1000.py",
           "run_qxs_reference_test1000.py", "run_e2_aspr_pilot.py", "utils/Evaluator.py")


def paper_inputs():
    ids, pairs, source, _, meta = inputs()
    archives = meta["archives"]
    b0_metrics = Path(source["archive"]) / "metrics.csv"
    baseline = read_test_rows(b0_metrics, ids)[:-2]
    archives["b0"].update(metrics=b0_metrics.as_posix(), metrics_sha256=sha256_file(b0_metrics))
    # The other archives supply saved images. Their reference-profile scores are not inputs to this report.
    for arm in (key for key in METHODS if key != "b0"):
        archives[arm].pop("metrics")
        archives[arm].pop("metrics_sha256")
    meta.update(metric_profile=PROFILE, metric_source_sha256={"utils/Evaluator.py": sha256_file(Path("utils/Evaluator.py"))})
    return ids, pairs, baseline, meta


def score_vector(row):
    return tuple(float(row[name]) if row[name] else float("nan") for name in METRICS)


def report(work, ids, pairs, baseline, meta, *, smoke=False):
    results = {}
    for arm in METHODS:
        folder = work / arm
        folder.mkdir()
        rows = baseline
        if arm != "b0" or smoke:
            score_saved({"archive": meta["archives"][arm]["image_archive"]}, pairs, folder, evaluator=PaperEvaluator)
            rows = read_test_rows(folder / "metrics.csv", ids)[:-2]
            if arm == "b0":
                np.testing.assert_allclose(score_vector(rows[0]), score_vector(baseline[0]), rtol=0, atol=5.01e-7)
                rows = baseline
        results[arm] = [(score_vector(row), (), ()) for row in rows]

    summary = summarize(work, ids, results, list(combinations(METHODS, 2)), diagnostic_fields=(), source_metrics=())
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
        archive = meta["archives"][arm]
        entries.append(dict(
            id=f"{GROUP}-{arm}", comparable_group=GROUP, method=METHODS[arm], task="fusion",
            status="archived_test_comparison", dataset="QXS-SAROPT", split="test", offset=0,
            sample_count=len(ids), selected_scene_ids=ids, split_manifest=meta["split_manifest"],
            split_manifest_sha256=meta["split_manifest_sha256"], checkpoint=archive["checkpoint"],
            checkpoint_sha256=archive["checkpoint_sha256"], metadata_path=(OUTPUT / "run_metadata.json").as_posix(),
            metric_profile=PROFILE, output_policy=meta["output_policy"], result_dir=(OUTPUT / arm).as_posix(),
            raw_metrics=(OUTPUT / arm / "metrics.csv").as_posix(), metrics=metrics,
            notes=f"旧版 paper 口径复评，训练图对 {archive['training_pairs']}，原始图像见 {archive['image_archive']}。",
            metric_source=dict(type="json_paths", path=summary.as_posix(), paths={key: [arm, key] for key in metrics}),
        ))
    register_many_safely(entries)


def main():
    os.chdir(Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Verify the original B0 scores and rescore one scene per method")
    args = parser.parse_args()
    ids, pairs, baseline, meta = paper_inputs()
    if args.smoke:
        work = Path("tmp") / f"cddfuse_lwpd_paper_smoke_{uuid4().hex}"
        work.mkdir(parents=True)
        report(work, ids[:1], pairs[:1], baseline[:1], meta, smoke=True)
        print((work / "comparison.csv").resolve(), flush=True)
        return
    if not cached_report(OUTPUT, meta):
        work = pending(OUTPUT)
        report(work, ids, pairs, baseline, meta)
        publish(OUTPUT, work, meta, SOURCES, ids)
    register(read_json(OUTPUT / "run_metadata.json"))
    print((OUTPUT / "comparison.csv").resolve(), flush=True)


if __name__ == "__main__":
    main()
