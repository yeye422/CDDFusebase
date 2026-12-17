"""P6-D0 input audit and archive-only association analysis."""

import argparse
import csv
from pathlib import Path
import cv2
import numpy as np
import scipy
from scipy.stats import rankdata
import cddfuse_p6d0 as core
from run_cddfuse_p5c import a, d, p, save_once
from run_cddfuse_p6a2 import configure

ROOT = Path("test_result/cddfuse_p6d0_v1")
E7 = Path("test_result/cddfuse_source_audit_v1/b8a13a7411ef")
E16 = Path("test_result/cddfuse_r5_e16_rgb_paper_test1000_v1/432c89d8e8ef")
PILOT = Path("test_result/cddfuse_p6a2_v1/df47309b6838_dev16")
TRAIN = Path("models/cddfuse_p6a2_v1/000e57b2d26c/protocol.json")
BANDS = ("all", "lt12000", "ge12000")
INPUTS = "valid_fraction o_std s_std o_sat_full s_sat_full o_EN s_EN o_AG s_AG o_SF s_SF o_hf s_hf cc grad_cc I_s G_s G_s_mass G_core_s G_s_strong target_disagree target_incompatible orientation offset_px zone_sar_private P_s_full".split()
LINK = "I_s G_s G_s_mass G_core_s G_s_strong s_minus_o_AG s_minus_o_hf s_minus_o_span target_disagree target_incompatible orientation offset_px".split()
METRICS = "MI_O MI_S SSIM_O SSIM_S MI Qabf Nabf SCD MS_SSIM VIF".split()


def band(i):
    return BANDS[1 if int(i) < 12000 else 2]


def subset(ids, k):
    return [i for i in ids if k == "all" or band(i) == k]


def archived(folder, arm, ids, flat=False):
    result = {i: {} for i in ids}
    for path in (
        [folder / (arm + ".csv")]
        if flat
        else [folder / arm / "metrics.csv", folder / arm / "diagnostics.csv"]
    ):
        with path.open(encoding="utf-8-sig") as fh:
            rows = [v for v in csv.DictReader(fh) if v["image"] not in ("mean", "std")]
        if len(rows) != len(ids) or {v["image"] for v in rows} != set(ids):
            raise ValueError("Archive cohort mismatch " + str(path))
        for row in rows:
            result[row["image"]].update(
                {k: float(row[k] or "nan") for k in METRICS if k in row}
            )
    for v in result.values():
        if not set(METRICS) <= v.keys():
            raise ValueError("Missing archive metrics")
        np.testing.assert_allclose(v["MI"], v["MI_O"] + v["MI_S"], atol=1e-6)
        v["ssim_gap"] = v["SSIM_S"] - v["SSIM_O"]
        v["near_s"] = float(v["SSIM_S"] >= 0.95) if np.isfinite(v["SSIM_S"]) else np.nan
    return result


def plan(device):
    m = p.read(p.MANIFEST)
    d.validate_manifest_splits(m)
    if p.sha(p.MANIFEST) != p.SPLIT_SHA:
        raise ValueError("Split changed")
    groups = {k: list(map(str, m["splits"][k])) for k in ("train", "val", "test")}
    if list(map(len, groups.values())) != [8000, 1000, 1000]:
        raise ValueError("Unexpected split sizes")
    reference = p.read(TRAIN)
    groups.update(train1024=reference["train_ids"], dev16=reference["pilot"])
    if not set(groups["train1024"]) <= set(groups["train"]):
        raise ValueError("Pilot train IDs")
    assets = [TRAIN]
    hist = {}
    for tag, folder, arms in [
        ("dev160", E7 / "dev", ("R0", "R5")),
        ("confirm160", E7 / "confirm", ("R0", "R5")),
        ("test", E16, ("control", "R5")),
        ("dev16", PILOT, ("J2", "J3")),
    ]:
        meta = p.read(folder / "run_metadata.json")
        assets.append(folder / "run_metadata.json")
        flat = tag.endswith("160")
        policy = meta["protocol"] if flat else meta
        if (policy["metric_profile"], policy["output_policy"]) != (
            "paper",
            "saved_rgb_uint8_then_y",
        ):
            raise ValueError("Scoring mismatch")
        if tag == "test":
            if (
                meta["scene_ids"] != groups["test"]
                or meta["split_manifest_sha256"] != p.SPLIT_SHA
            ):
                raise ValueError("R5 test IDs")
        else:
            manifest = folder / "selected_split_manifest.json"
            assets.append(manifest)
            ids = p.read(manifest)["splits"]["val"]
            if p.sha(manifest) != meta["manifest_sha256"] or not set(ids) <= set(
                groups["val"]
            ):
                raise ValueError("Val archive")
            if flat:
                if len(ids) != 160 or policy["manifest"] != p.SPLIT_SHA:
                    raise ValueError("R5 val IDs")
                groups[tag] = ids
            elif ids != groups[tag]:
                raise ValueError("Pilot val IDs")
        source = folder / "e7" if flat else folder
        for arm in arms:
            assets.extend(
                [source / (arm + ".csv")]
                if flat
                else [source / arm / "metrics.csv", source / arm / "diagnostics.csv"]
            )
        hist[tag] = (arms, *[archived(source, arm, groups[tag], flat) for arm in arms])
    files = [
        __file__,
        core.__file__,
        d.__file__,
        p.__file__,
        d.probe.__file__,
        "utils/loss.py",
        "train_OS.py",
        "run_cddfuse_p6a2.py",
    ]
    spec = dict(
        groups=groups,
        manifest=p.SPLIT_SHA,
        device=d.device_identity(device),
        numpy=np.__version__,
        opencv=cv2.__version__,
        scipy=scipy.__version__,
        code={Path(f).name: p.sha(f) for f in files},
        archives={f.as_posix(): p.sha(f) for f in assets},
        threshold=12000,
    )
    return m, spec, hist


def finite(v):
    x = np.asarray(v, float)
    return x[np.isfinite(x)]


def summary(x):
    z = finite(x)
    if not len(z):
        return dict(n=0, mean=None, std=None, q05=None, median=None, q95=None)
    return dict(
        n=len(z),
        mean=z.mean(),
        std=z.std(),
        q05=np.quantile(z, 0.05),
        median=np.median(z),
        q95=np.quantile(z, 0.95),
    )


def distance(x, y):
    x, y = map(finite, (x, y))
    if not len(x) or not len(y):
        return dict(nx=len(x), ny=len(y), delta=None, smd=None, ks=None)
    z = np.sort(np.r_[x, y])
    cdf = lambda a: np.searchsorted(np.sort(a), z, side="right") / len(a)
    sd = np.sqrt((x.var() + y.var()) * 0.5)
    gap = y.mean() - x.mean()
    return dict(
        nx=len(x),
        ny=len(y),
        delta=gap,
        smd=gap / sd if sd > 1e-12 else (0.0 if abs(gap) < 1e-12 else None),
        ks=np.max(abs(cdf(x) - cdf(y))),
    )


def association(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 8 or np.ptp(x) < 1e-12 or np.ptp(y) < 1e-12:
        return dict(n=n, rho=None)
    return dict(n=n, rho=float(np.corrcoef(rankdata(x), rankdata(y))[0, 1]))


def table(work, groups, features, hist):
    fields = list(next(iter(features.values())))
    values = lambda ids, key: [features[i][key] for i in ids]
    means = {}
    stats = []
    for name, ids in groups.items():
        for k in BANDS:
            part = subset(ids, k)
            for h in fields:
                row = summary(values(part, h))
                stats.append(dict(cohort=name, band=k, feature=h, **row))
                means[name, k, h] = row["mean"]
    a.table(work / "distributions.csv", stats)
    gaps = []
    pairs = [
        ("train", "val"),
        ("train", "test"),
        ("val", "test"),
        ("val", "dev160"),
        ("val", "confirm160"),
        ("train1024", "dev16"),
        ("val", "dev16"),
    ]
    for name, ids in groups.items():
        for h in fields:
            gaps.append(
                dict(
                    comparison=name,
                    band="ge_minus_lt",
                    feature=h,
                    **distance(
                        values(subset(ids, BANDS[1]), h),
                        values(subset(ids, BANDS[2]), h),
                    ),
                )
            )
    for left, right in pairs:
        for k in BANDS:
            for h in fields:
                gaps.append(
                    dict(
                        comparison=right + "_minus_" + left,
                        band=k,
                        feature=h,
                        **distance(
                            values(subset(groups[left], k), h),
                            values(subset(groups[right], k), h),
                        ),
                    )
                )
    a.table(work / "distances.csv", gaps)
    links = []
    paired = []
    for tag, (arms, x, y) in hist.items():
        for k in BANDS:
            ids = subset(groups[tag], k)
            for target in x[ids[0]] if ids else []:
                l = np.asarray([x[i][target] for i in ids])
                rr = np.asarray([y[i][target] for i in ids])
                ok = np.isfinite(l) & np.isfinite(rr)
                delta = rr - l
                paired.append(
                    dict(
                        cohort=tag,
                        band=k,
                        control=arms[0],
                        candidate=arms[1],
                        metric=target,
                        n=ok.sum(),
                        before=l[ok].mean() if ok.any() else None,
                        after=rr[ok].mean() if ok.any() else None,
                        delta=delta[ok].mean() if ok.any() else None,
                    )
                )
                for key in LINK:
                    for response, v in ((arms[0], l), (arms[1], rr), ("delta", delta)):
                        links.append(
                            dict(
                                cohort=tag,
                                band=k,
                                input=key,
                                response=response,
                                metric=target,
                                **association(
                                    values(ids, key), np.where(ok, v, np.nan)
                                ),
                            )
                        )
    a.table(work / "archive_by_band.csv", paired)
    a.table(work / "associations.csv", links)
    report(work, groups, means, gaps, links, paired)


def fmt(v):
    return "—" if v is None else f"{v:.4f}"


def report(work, groups, means, gaps, links, paired):
    lines = [
        "# P6-D0 输入分布与监督目标来源",
        "",
        "## 清单构成",
        "",
        "|子集|景数|编号低于 12000|占比|",
        "|---|---:|---:|---:|",
    ]
    for name, ids in groups.items():
        n = len(subset(ids, BANDS[1]))
        lines.append(f"|{name}|{len(ids)}|{n}|{n/len(ids):.2%}|")
    lines += [
        "",
        "## 输入及目标的逐景均值",
        "",
        "|特征|训练|验证|测试|训练低编号|训练高编号|",
        "|---|---:|---:|---:|---:|",
    ]
    for h in INPUTS:
        lines.append(
            "|"
            + h
            + "|"
            + "|".join(
                fmt(means[name, k, h])
                for name, k in [
                    ("train", "all"),
                    ("val", "all"),
                    ("test", "all"),
                    ("train", BANDS[1]),
                    ("train", BANDS[2]),
                ]
            )
            + "|"
        )
    lines += [
        "",
        "## 分布差异",
        "",
        "SMD 为右侧目标组减参照组的标准化均值差，KS 为经验累积分布最大间距。每组列出核心特征中 KS 最大的三项。",
        "",
        "|比较|范围|特征|SMD|KS|",
        "|---|---|---|---:|---:|",
    ]
    for name, k in [
        ("val_minus_train", "all"),
        ("test_minus_train", "all"),
        ("test_minus_val", "all"),
        ("train", "ge_minus_lt"),
        ("val", "ge_minus_lt"),
        ("test", "ge_minus_lt"),
        ("dev16_minus_train1024", "all"),
    ]:
        rows = [
            v
            for v in gaps
            if v["comparison"] == name
            and v["band"] == k
            and v["feature"] in INPUTS
            and v["ks"] is not None
        ]
        for row in sorted(rows, key=lambda t: -t["ks"])[:3]:
            lines.append(
                f"|{name}|{k}|{row['feature']}|{fmt(row['smd'])}|{fmt(row['ks'])}|"
            )
    lines += [
        "",
        "## 梯度目标的 SAR 幅值份额与成图的关系",
        "",
        "每行只使用同一历史比较组。前两列相关系数对应 SSIM-S 减 SSIM-O，其余为候选减对照的指标差与输入份额的 Spearman 相关。少于 8 个有效场景或常量列留空。",
        "",
        "|组|范围|对照|候选|ΔMI|ΔNabf|ΔVIF|",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for name, model in [
        ("dev160", ("R0", "R5")),
        ("confirm160", ("R0", "R5")),
        ("test", ("control", "R5")),
        ("dev16", ("J2", "J3")),
    ]:
        for k in BANDS:
            sub = {
                (v["response"], v["metric"]): v["rho"]
                for v in links
                if v["cohort"] == name and v["band"] == k and v["input"] == "G_s_mass"
            }
            metrics = [(arm, "ssim_gap") for arm in model] + [
                ("delta", h) for h in ("MI", "Nabf", "VIF")
            ]
            lines.append(
                f"|{name} {model[0]}→{model[1]}|{k}|"
                + "|".join(fmt(sub.get(t)) for t in metrics)
                + "|"
            )
    lines += [
        "",
        "## 只替换两编号段的组成比例",
        "",
        "按完整验证集的两段比例重新组合各组的 Nabf 差值。只量化构成效应，不能校正段内差异或训练轮次。",
        "",
        "|组|原始差值|验证集比例下的差值|",
        "|---|---:|---:|",
    ]
    weight = len(subset(groups["val"], BANDS[1])) / len(groups["val"])
    for name in ("dev160", "confirm160", "test", "dev16"):
        z = {
            v["band"]: v["delta"]
            for v in paired
            if v["cohort"] == name and v["metric"] == "Nabf"
        }
        if all(z.get(k) is not None for k in BANDS):
            lines.append(
                f"|{name}|{fmt(z['all'])}|{fmt(weight*z[BANDS[1]]+(1-weight)*z[BANDS[2]])}|"
            )
    lines += [
        "",
        "## 梯度与亮度归属的分布差异",
        "",
        "下表为 KS 距离，0 表示两组的经验分布相同。若编号段间差异大、划分间差异小，优先核查数据内部异质性。",
        "",
        "|特征|训练与验证|训练与测试|训练集两个编号段|验证集两个编号段|测试集两个编号段|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    lookup = {(v["comparison"], v["band"], v["feature"]): v["ks"] for v in gaps}
    for h in (
        "I_s",
        "G_s",
        "G_s_mass",
        "G_core_s",
        "target_incompatible",
        "s_minus_o_AG",
        "s_minus_o_hf",
        "png_ratio",
    ):
        vals = [
            lookup.get((k, "all", h)) for k in ("val_minus_train", "test_minus_train")
        ]
        vals.extend(lookup.get((k, "ge_minus_lt", h)) for k in ("train", "val", "test"))
        lines.append(f"|{h}|" + "|".join(fmt(v) for v in vals) + "|")
    lines += [
        "",
        "编号段只用于事后分析。I_s、G_s 是 SAR 严格占优的像素比例，平局另计。G_s_mass 按最大梯度幅值加权并平分平局。监督目标的来源不等于模型反向梯度贡献。详见运行协议。",
    ]
    (work / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def scan(m, groups, work, device):
    losses = d.FP32Losses().to(device)
    features = {}
    for key in ("train", "val", "test"):
        ids = groups[key]
        for start in range(0, len(ids), 100):
            batch = ids[start : start + 100]
            path = work / "chunks" / f"{key}_{start:04d}.json"
            if not path.exists():
                rows = {}
                for i in batch:
                    pair = p.image_pair(m, i)
                    rows[i] = core.analyze(*p.sources(*pair), losses, device)
                    o, s = [path.stat().st_size / 1024 for path in pair]
                    rows[i].update(o_kib=o, s_kib=s, png_ratio=s / o)
                save_once(path, rows)
            rows = p.read(path)
            if list(rows) != batch:
                raise ValueError("Chunk scene mismatch")
            features.update(rows)
            print(key, start + len(batch), "/", len(ids), flush=True)
        a.table(
            work / (key + ".csv"),
            [dict(scene=i, band=band(i), **features[i]) for i in ids],
        )
    return features


def register(out, token, groups):
    meta = p.read(out / "run_metadata.json")
    if meta["protocol"] != token or any(
        p.sha(out / k) != h for k, h in meta["artifacts"].items()
    ):
        raise ValueError("Result changed")
    entries = []
    for split in ("train", "val", "test"):
        group = "QXS-P6D0-" + token[:12] + "-" + split.upper()
        entries.append(
            dict(
                id=group + "-INPUT",
                comparable_group=group,
                task="diagnostic",
                status="source_audit_complete",
                method="P6-D0 source-only",
                dataset="QXS-SAROPT",
                split=split,
                offset=0,
                sample_count=len(groups[split]),
                split_manifest=p.MANIFEST.as_posix(),
                split_manifest_sha256=p.SPLIT_SHA,
                metadata_path=(out / "run_metadata.json").as_posix(),
                result_dir=out.as_posix(),
                raw_metrics=(out / (split + ".csv")).as_posix(),
                metrics={},
            )
        )
    d.register_many(entries)


def inventory(m, groups):
    # Fingerprint the file inventory without loading pixels.
    files = []
    for key in ("train", "val", "test"):
        for i in groups[key]:
            for f in p.image_pair(m, i):
                st = f.stat()
                files.append((f.as_posix(), st.st_size, st.st_mtime_ns))
    return a.digest(files)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["check", "smoke", "all"])
    parser.add_argument("--device", choices=["cuda"], required=True)
    args = parser.parse_args()
    configure()
    device = d.cuda_device(args.device)
    m, spec, hist = plan(device)
    groups = spec["groups"]
    for key, ids in groups.items():
        n = len(subset(ids, BANDS[1]))
        print(key, len(ids), n, len(ids) - n, f"{n/len(ids):.2%}")
    if args.mode == "check":
        return
    if args.mode == "smoke":
        i = "4666"
        result = core.analyze(
            *p.sources(*p.image_pair(m, i)), d.FP32Losses().to(device), device
        )
        print(i, {h: result[h] for h in INPUTS})
        return
    spec["inventory"] = inventory(m, groups)
    token = a.digest(spec)
    out = ROOT / token[:12]
    print(out, flush=True)
    if not out.exists():
        work = out.with_name("." + out.name + "-pending")
        save_once(work / "plan.json", spec)
        features = scan(m, groups, work, device)
        table(work, groups, features, hist)
        if inventory(m, groups) != spec["inventory"]:
            raise ValueError("Sources changed during run")
        artifacts = {
            f.relative_to(work).as_posix(): p.sha(f)
            for f in work.rglob("*")
            if f.is_file() and f.name != "run_metadata.json"
        }
        p.write(
            work / "run_metadata.json",
            dict(
                protocol=token,
                split_manifest_sha256=p.SPLIT_SHA,
                task="input statistics and archive associations; no fusion inference",
                device=spec["device"],
                artifacts=artifacts,
            ),
        )
        work.rename(out)
    register(out, token, groups)
    print((out / "report.md").read_text(encoding="utf8"))
    print("OK", out)


if __name__ == "__main__":
    main()
