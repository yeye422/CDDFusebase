"""Paired attribution from the four existing RGB-to-Y paper test1000 archives."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
ARCHIVES = {
    "historical": ("qxs_historical_lwpd_e2_rgb_paper_test1000_v1", "lwpd_e2"),
    "control": ("qxs_cddfuse_lwpd_matched_rgb_paper_test1000_v1", "control"),
    "replacement": ("qxs_cddfuse_lwpd_matched_rgb_paper_test1000_v1", "lwpd"),
    "anchor": ("qxs_optical_base_lwpd_e2_rgb_paper_test1000_v1", "optical_base"),
}
PAIRS = (("historical", "control"), ("replacement", "control"), ("anchor", "control"),
         ("anchor", "replacement"), ("historical", "replacement"), ("historical", "anchor"))
METRICS = ("FMI", "Nabf", "Qabf", "VIF")
REPETITIONS, SEED = 5000, 42


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_archive(folder, arm):
    base = ROOT / "test_result" / folder
    metadata = base / "run_metadata.json"
    metrics = base / arm / "metrics.csv"
    meta = json.loads(metadata.read_text(encoding="utf-8"))
    ids = meta["scene_ids"]
    with metrics.open(newline="", encoding="utf-8-sig") as handle:
        rows = [r for r in csv.DictReader(handle) if r["image"] not in ("mean", "std")]
    if len(set(ids)) != 1000 or [r["image"] for r in rows] != ids:
        raise ValueError(f"Unexpected test1000 coverage or ordering: {metrics}")
    provenance = {name: meta[name] for name in
                  ("split", "split_manifest_sha256", "metric_profile", "output_policy", "conversion")}
    if (provenance["split"], provenance["metric_profile"], provenance["output_policy"]) != (
        "test", "paper", "saved_rgb_uint8_then_y"
    ):
        raise ValueError(f"Unexpected scoring input or profile: {metadata}")
    records = {r["image"]: {m: float(r[m]) if r[m] else float("nan") for m in METRICS} for r in rows}
    return ids, provenance, records, dict(
        metrics=metrics.relative_to(ROOT).as_posix(), metrics_sha256=digest(metrics),
        metadata=metadata.relative_to(ROOT).as_posix(), metadata_sha256=digest(metadata),
        rgb_archive=meta["rgb_archives"][arm], checkpoint=meta["checkpoints"].get(arm),
    )


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def paired_statistics(delta, metric, draws):
    better = delta < 0 if metric == "Nabf" else delta > 0
    # Resample paired scenes. Use the same draws for mean, median and win rate.
    sampled = delta[draws]
    sampled_wins = better[draws].mean(axis=1)
    result = dict(n=len(delta), delta_mean=delta.mean(), delta_median=np.median(delta),
                  improved_n=int(np.count_nonzero(better)), improved_fraction=better.mean(),
                  ties_n=int(np.count_nonzero(delta == 0)))
    for name, values in (("mean", sampled.mean(axis=1)), ("median", np.median(sampled, axis=1)),
                         ("improved_fraction", sampled_wins)):
        result[f"{name}_ci_low"], result[f"{name}_ci_high"] = np.quantile(values, (.025, .975))
    return result


def example_groups(rows):
    worsening = [r for r in rows if r["replacement_minus_control_Nabf"] > 0]
    better = [r for r in rows if r["anchor_minus_replacement_Nabf"] < 0
              and r["anchor_minus_replacement_FMI"] > 0]
    tradeoff = [r for r in rows if r["anchor_minus_replacement_Nabf"] < 0
                and r["anchor_minus_replacement_FMI"] < 0 and r["anchor_minus_replacement_VIF"] < 0]
    # Sum ranks of FMI and VIF losses to avoid combining their raw units.
    ranks = {r["scene_id"]: 0 for r in tradeoff}
    for metric in ("FMI", "VIF"):
        for rank, row in enumerate(sorted(tradeoff, key=lambda r: (r[f"anchor_minus_replacement_{metric}"], r["scene_id"]))):
            ranks[row["scene_id"]] += rank
    return {
        "replacement_artifacts": sorted(worsening, key=lambda r: (-r["replacement_minus_control_Nabf"], r["scene_id"])),
        "anchor_recovery": sorted(better, key=lambda r: (-r["anchor_minus_replacement_FMI"],
                                                         r["anchor_minus_replacement_Nabf"], r["scene_id"])),
        "anchor_tradeoff": sorted(tradeoff, key=lambda r: (ranks[r["scene_id"]], r["scene_id"])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    archives = {name: read_archive(*spec) for name, spec in ARCHIVES.items()}
    ids, provenance = archives["control"][:2]
    if any(archive[:2] != (ids, provenance) for archive in archives.values()):
        raise ValueError("Four-way scene IDs and RGB paper provenance must match")
    shared = {m: [scene for scene in ids if all(np.isfinite(a[2][scene][m]) for a in archives.values())]
              for m in METRICS}
    shared_sets = {m: set(scenes) for m, scenes in shared.items()}
    rows = []
    for scene in ids:
        row = dict(scene_id=scene)
        for m in METRICS:
            for name, archive in archives.items():
                value = archive[2][scene][m]
                row[f"{name}_{m}"] = value if np.isfinite(value) else None
            for candidate, control in PAIRS:
                row[f"{candidate}_minus_{control}_{m}"] = (
                    row[f"{candidate}_{m}"] - row[f"{control}_{m}"] if scene in shared_sets[m] else None
                )
        rows.append(row)
    rng = np.random.default_rng(SEED)
    summary = []
    for m in METRICS:
        n = len(shared[m])
        if not n:
            raise ValueError(f"No common finite scenes for {m}")
        draws = rng.integers(n, size=(REPETITIONS, n), dtype=np.int32)
        for candidate, control in PAIRS:
            field = f"{candidate}_minus_{control}_{m}"
            delta = np.array([r[field] for r in rows if r[field] is not None])
            summary.append(dict(candidate=candidate, reference=control, metric=m,
                                **paired_statistics(delta, m, draws)))
    groups = example_groups([r for r in rows if all(r["scene_id"] in shared_sets[m] for m in METRICS)])
    examples = []
    for group, matches in groups.items():
        for rank, row in enumerate(matches[:8], 1):
            examples.append(dict(category=group, eligible_n=len(matches), rank=rank, **row,
                                 **{f"{name}_rgb": (Path(archive[3]["rgb_archive"]) / f'{row["scene_id"]}.png').as_posix()
                                    for name, archive in archives.items()}))
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "scene_deltas.csv", rows)
    write_csv(out / "paired_summary.csv", summary)
    write_csv(out / "scene_examples.csv", examples)
    meta = dict(protocol=provenance, scene_count=len(ids), repetitions=REPETITIONS, seed=SEED,
                common_counts={m: len(scenes) for m, scenes in shared.items()},
                candidate_counts={key: len(matches) for key, matches in groups.items()},
                sources={name: a[3] for name, a in archives.items()})
    (out / "provenance.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = ["# 四版 LWPD test1000 逐景归因", "",
              "复用已有 RGB→Y 的 paper 指标。每项比较使用四版共同有限的场景，"
              "差值为前者减后者。改善严格按指标方向判定，Nabf 越低越好，其余三项越高越好。"
              "区间为基于逐景配对重采样 5000 次的 95% 百分位区间。", "",
              "| 比较 | 指标 | 共同景数 | 平均 Δ [95% CI] | 中位 Δ [95% CI] | 改善景比例 |",
              "| --- | --- | ---: | ---: | ---: | ---: |"]
    for row in summary:
        report.append("| {candidate} − {reference} | {metric} | {n} | "
                      "{delta_mean:+.5f} [{mean_ci_low:+.5f}, {mean_ci_high:+.5f}] | "
                      "{delta_median:+.5f} [{median_ci_low:+.5f}, {median_ci_high:+.5f}] | "
                      "{improved_n}/{n} ({improved_fraction:.1%}) |".format(**row))
    report.extend(("", "## 样本索引", ""))
    labels = {"replacement_artifacts": "仅替换版相对原版 Nabf 增幅最大",
              "anchor_recovery": "锚定版相对仅替换版 Nabf 下降、FMI 回升，按 FMI 回升排序",
              "anchor_tradeoff": "锚定版相对仅替换版 Nabf 下降、FMI 和 VIF 均下降，按两项损失名次之和排序"}
    for group, matches in groups.items():
        report.append(f"- {labels[group]}，共 {len(matches)} 景。"
                      f"前八景为 {', '.join(r['scene_id'] for r in matches[:8])}。")
    report.extend(("", "这些案例用于解释已有测试结果。幅值和指标差值只能筛出候选场景，"
                   "是否削弱有效结构需要核对原图和现有融合图。", ""))
    (out / "report.md").write_text("\n".join(report), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
