"""Score saved V2-H R4 fusion images with the original QXS paper metric profile."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

import run_qxs_reference_test1000 as qxs
from diagnose_e2_v2h_supervision import begin_run
from run_e2_aspr_pilot import summarize
from run_e2_drpr_pilot import register_many_safely
from run_e2_v1_rel_test1000 import IMAGE_KINDS, METRICS, V2_OUTPUT, archive_images, checkpoint
from utils.Evaluator import PaperEvaluator


OUTPUT = V2_OUTPUT.with_name("test1000_legacy_paper_v1")
R4 = V2_OUTPUT / "v2_h_r4_vs_e2" / "v2_h_r4"
E2 = Path("test_result/lwpd_qxs_full_v1/e2_seed42_test1000")
EXTERNAL = Path("../comparation/results/qxs_torch_cuda_test1000")
METHODS = (
    ("wavelet", "Wavelet", qxs.BASELINES), ("u2fusion", "U2Fusion", qxs.BASELINES),
    ("laplacian", "Laplacian", qxs.BASELINES), ("emma", "EMMA", EXTERNAL),
    ("swinfusion", "SwinFusion", EXTERNAL), ("mlfuse", "MLFuse", EXTERNAL),
    ("tita", "TITA", EXTERNAL), ("e2", "LWPD E2", None),
)
CANDIDATE = "v2_h_r4"
LABELS = {**{key: label for key, label, _ in METHODS}, CANDIDATE: "V2-H 第 4 轮"}
TABLES = (("信息量、边缘与结构", ("MI", "FMI", "Qabf", "Nabf", "SSIM", "MS_SSIM", "VIF")),
          ("其余指标", ("EN", "PSNR", "AG", "SF", "SD", "CC", "SCD")))


def metric_rows(path, full_ids, ids):
    rows = qxs.read_test_rows(path, full_ids)
    values = {row["image"]: tuple(float(row[key]) for key in METRICS) for row in rows[:-2]}
    return [(values[scene], (), ()) for scene in ids]


def references(full_ids, ids, manifest, manifest_hash):
    sources, results = {}, {}
    for root in (qxs.BASELINES, EXTERNAL):
        protocol = qxs.read_json(root / "protocol.json")
        if (protocol["image_ids"], protocol["split_manifest_sha256"], protocol["metric_profile"]) != (
                full_ids, manifest["splits_sha256"], "PaperEvaluator (14 metrics)"):
            raise ValueError(f"Incompatible paper protocol: {root}")
    e2_path = E2 / "run_metadata.json"
    e2 = qxs.read_json(e2_path)
    if (e2["selected_scene_ids"], e2["split_manifest_sha256"], e2["metric_profile"], e2["output_range_policy"]) != (
            full_ids, manifest_hash, "paper", "clamp"):
        raise ValueError("LWPD E2 archived paper results use another protocol")
    for key, _, root in METHODS:
        metrics = (E2 if root is None else root / key) / "metrics.csv"
        metadata = e2_path if root is None else root / "protocol.json"
        sources[key] = dict(metrics=metrics.as_posix(), metrics_sha256=qxs.sha256_file(metrics),
                            metadata=metadata.as_posix(), metadata_sha256=qxs.sha256_file(metadata))
        results[key] = metric_rows(metrics, full_ids, ids)
    return sources, results


def markdown(work, results):
    arrays = {arm: np.asarray([row[0] for row in rows], dtype=float) for arm, rows in results.items()}
    common = np.isfinite(np.stack(list(arrays.values()))).all(axis=0)
    lines = ["# QXS-SAROPT test1000 对比结果", "", "旧版 PaperEvaluator。各指标使用九种方法共同有限的场景。"]
    for title, keys in TABLES:
        indices = [METRICS.index(key) for key in keys]
        names = {"Qabf": "QAB/F", "Nabf": "NAB/F", "MS_SSIM": "MS-SSIM"}
        headers = tuple(names.get(key, key) + ("↓" if key == "Nabf" else "↑") for key in keys)
        counts = [int(common[:, i].sum()) for i in indices]
        scores = {arm: [float(values[common[:, i], i].mean()) if n else None for i, n in zip(indices, counts)]
                  for arm, values in arrays.items()}
        best = [(min if key == "Nabf" else max)(v) if count else None
                for key, count, v in zip(keys, counts, zip(*scores.values()))]
        lines.extend(("", f"### {title}", "", "| 方法 | " + " | ".join(headers) + " |",
                      "| --- |" + " ---: |" * len(keys)))
        for arm, row in scores.items():
            rendered = []
            for value, top, key in zip(row, best, keys):
                shown = "—" if value is None else f"{value:.6f}" if key == "Nabf" and abs(value) < .0001 else f"{value:.4f}"
                rendered.append(f"**{shown}**" if value is not None and value == top else shown)
            lines.append("| " + " | ".join((LABELS[arm], *rendered)) + " |")
        lines.append("| 共同有效场景 | " + " | ".join(map(str, counts)) + " |")
    (work / "comparison_14_metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def register(output):
    meta_file = output / "run_metadata.json"
    meta = qxs.read_json(meta_file)
    if meta["smoke"]:
        raise ValueError("Smoke results are excluded from registration")
    group = "QXS-V2-H-R4-TEST1000-LEGACY-PAPER-" + hashlib.sha256(output.as_posix().encode()).hexdigest()[:12].upper()
    metrics_file = output / "registry_metrics.json"
    metrics = qxs.read_json(metrics_file)[CANDIDATE]
    folder = output / CANDIDATE
    register_many_safely([dict(id=f"{group}-{CANDIDATE}", comparable_group=group, method=LABELS[CANDIDATE],
        dataset="QXS-SAROPT", task="fusion", status="test_complete", split="test", offset=0,
        sample_count=len(meta["scene_ids"]), selected_scene_ids=meta["scene_ids"], result_dir=folder.as_posix(),
        metadata_path=meta_file.as_posix(), raw_metrics=(folder / "metrics.csv").as_posix(),
        checkpoint=meta["checkpoint"], checkpoint_sha256=meta["checkpoint_sha256"], split_manifest=meta["split_manifest"],
        split_manifest_sha256=meta["split_manifest_sha256"], metric_profile="paper", output_policy="clamp_then_uint8",
        metrics=metrics, metric_source=dict(type="json_paths", path=metrics_file.as_posix(),
                                           paths={key: [CANDIDATE, key] for key in metrics}))])


def run(output, smoke):
    splits, manifest = qxs.manifest_pairs(qxs.DATA, qxs.MANIFEST)
    pairs = splits["test"]
    full_ids = [o.stem for o, _ in pairs]
    manifest_hash = qxs.sha256_file(qxs.MANIFEST)
    archived_meta = R4 / "reference_metadata.json"
    archived = qxs.read_json(archived_meta)
    if (len(full_ids), archived["scene_ids"], archived["split_manifest_sha256"], archived["training_round"],
        archived["continuation_policy"], archived["output_policy"]) != (
            1000, full_ids, manifest_hash, 4, "matched_adamw_restart", "clamp_then_uint8"):
        raise ValueError("Expected the formal V2-H R4 archive for the locked test1000")
    model = checkpoint(archived["checkpoint"], archived["checkpoint_sha256"])
    images = archive_images({key: (R4 / key).as_posix() for key in IMAGE_KINDS}, full_ids)
    if smoke:
        pairs = pairs[:1]
    ids = [o.stem for o, _ in pairs]
    sources, results = references(full_ids, ids, manifest, manifest_hash)
    work = begin_run(output)
    candidate = work / CANDIDATE
    candidate.mkdir()
    qxs.score_saved({"archive": R4.as_posix()}, pairs, candidate, evaluator=PaperEvaluator)
    results[CANDIDATE] = metric_rows(candidate / "metrics.csv", ids, ids)
    for arm in results:
        (work / arm).mkdir(exist_ok=True)
    means = summarize(work, ids, results, [("e2", CANDIDATE)], diagnostic_fields=(), source_metrics=())
    markdown(work, results)
    qxs.write_json(work / "registry_metrics.json", means)
    qxs.write_json(work / "run_metadata.json", dict(model, scene_ids=ids, smoke=smoke, split_manifest=qxs.MANIFEST.as_posix(),
        split_manifest_sha256=manifest_hash, metric_profile="paper", output_policy="clamp_then_uint8", images=images,
        archive=archived_meta.as_posix(), archive_sha256=qxs.sha256_file(archived_meta), historical_sources=sources,
        source_sha256={name: qxs.sha256_file(Path(name)) for name in (Path(__file__).name, "utils/Evaluator.py",
                                                                      "run_qxs_reference_test1000.py")}))
    work.rename(output)
    if not smoke:
        register(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--register-only", action="store_true")
    args = parser.parse_args()
    if args.smoke and (args.output_dir == OUTPUT or args.register_only):
        parser.error("Smoke requires a separate --output-dir")
    if args.register_only:
        register(args.output_dir)
    else:
        run(args.output_dir, args.smoke)


if __name__ == "__main__":
    main()
