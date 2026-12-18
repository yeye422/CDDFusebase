"""E16 archive-only dominance and complementary edge diagnostics, without inference."""

import argparse
import csv
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import torch
from scipy.stats import spearmanr

import cddfuse_p6d0 as source
from run_cddfuse_p6d0 import a, d, p, configure, save_once
from rescore_qxs_test1000_rgb_paper import rgb_y

ROOT = Path("test_result/e16_dominance_v1")
TEST = Path("test_result/c0_d3_e16_rgb_paper_test1000_v1/4da0cd30196b")
INPUT = Path("test_result/cddfuse_p6d0_v1/44737607ca25")
TEST_SHA = "2ac64e4fabc9dc714b9060f3151f2e19247662dd28ff30f520de5ff17e8369fe"
INPUT_SHA = "1832512c1f56b739cd09fb1502db724bc1b771dbfe2bfe5f773d80c0c777e748"
ARMS = ("control", "D3")
BANDS = ("low", "mid", "high")
LABELS = {"all": "全部", "low": "低于50%", "mid": "50%至不足90%", "high": "至少90%"}


def band(g):
    if not 0 <= g <= 1:
        raise ValueError("Invalid G_s_mass")
    return "low" if g < 0.5 else "mid" if g < 0.9 else "high"


def verified(path, digest):
    if p.sha(path) != digest:
        raise ValueError(f"Archive mismatch: {path}")
    return path


def table(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def protocol(device, smoke):
    meta = p.read(verified(TEST / "run_metadata.json", TEST_SHA))
    stats = p.read(verified(INPUT / "run_metadata.json", INPUT_SHA))
    manifest = p.read(verified(p.MANIFEST, p.SPLIT_SHA))
    ids = manifest["splits"]["test"]
    if (
        len(set(ids)) != 1000
        or len(ids) != 1000
        or meta["scene_ids"] != ids
        or meta["split_manifest_sha256"] != p.SPLIT_SHA
        or stats["split_manifest_sha256"] != p.SPLIT_SHA
        or meta["metric_profile"] != "paper"
        or meta["output_policy"] != "saved_rgb_uint8_then_y"
    ):
        raise ValueError("Different evaluation protocol")

    def locked(name):
        return verified(TEST / name, meta["artifacts"][name])

    g = table(verified(INPUT / "test.csv", stats["artifacts"]["test.csv"]))
    if [t["scene"] for t in g] != ids:
        raise ValueError("Source audit order")
    mass = {t["scene"]: float(t["G_s_mass"]) for t in g}
    scores = {}
    for k in ARMS:
        metrics = table(locked(k + "/metrics.csv"))
        diag = table(locked(k + "/diagnostics.csv"))
        if [t["image"] for t in metrics] != ids + ["mean", "std"] or [
            t["image"] for t in diag
        ] != ids:
            raise ValueError("Score order")
        for t, u in zip(metrics, diag):
            scores[k, t["image"]] = {
                n: float(v) if v else np.nan for n, v in (t | u).items() if n != "image"
            }
    if smoke:
        ids = ids[:1]
    files = {}
    hashes = {}
    for i in ids:
        row = p.read(locked("cache/" + i + ".json"))
        if (row["scene"], row["token"]) != (i, meta["protocol"]):
            raise ValueError("Wrong cached scene " + i)
        files[i] = (
            *p.image_pair(manifest, i),
            Path(meta["control_images"]) / "rgb" / (i + ".png"),
            TEST / "D3" / "rgb" / (i + ".png"),
        )
        hashes[i] = [p.sha(f) for f in files[i]]
        if hashes[i][2:] != [row["baseline_rgb"], row["hashes"]["rgb"]]:
            raise ValueError("Changed RGB " + i)
        band(mass[i])
    plan = dict(
        ids=ids,
        smoke=smoke,
        archives={str(TEST): TEST_SHA, str(INPUT): INPUT_SHA},
        split_manifest=p.MANIFEST.as_posix(),
        split_manifest_sha256=p.SPLIT_SHA,
        metric_profile="paper",
        output_policy=meta["output_policy"],
        checkpoints=meta["checkpoints"],
        rgb_dirs=[str(f.parent) for f in files[ids[0]][2:]],
        sha_order=["optical", "sar", "control", "D3"],
        input_hashes=hashes,
        device=d.device_identity(device),
        opencv=cv2.__version__,
        numpy=np.__version__,
        code={
            Path(f).name: p.sha(f)
            for f in (
                __file__,
                p.__file__,
                source.__file__,
                "rescore_qxs_test1000_rgb_paper.py",
                "utils/loss.py",
            )
        },
    )
    return plan, files, mass, scores


def distance(y, src, valid):
    err = np.abs(y.astype(np.int16) - src.astype(np.int16))[valid]
    if not err.size:
        raise ValueError("Empty SAR support")
    return dict(
        mae=float(err.mean()),
        **{f"within_{n}": float((err <= n).mean()) for n in (0, 1, 2, 5)},
    )


def private(g, refs, mask, j):
    n, signed, proj, align, reverse, _, over = p.region_values(g, g, refs, mask, j)
    out = dict(
        pixels=n,
        signed=signed,
        projection=proj,
        alignment=align,
        reverse=reverse,
        overshoot=over,
        retained=None,
        increment=None,
    )
    if n < p.MIN_REGION:
        return out
    target, other = refs[j], refs[1 - j]
    # Vector regression relative to the opposite source. Exact copies give 1 and 0.
    gx, gy = [(g[k] - other[k])[mask] for k in (0, 1)]
    dx, dy = [(target[k] - other[k])[mask] for k in (0, 1)]
    energy = dx * dx + dy * dy
    keep = (energy > p.EPS) & (target[2][mask] > p.EPS)
    if keep.sum() >= p.MIN_REGION:
        dot = gx * dx + gy * dy
        out["increment"] = float(dot[keep].sum() / energy[keep].sum())
        out["retained"] = float((dot[keep] >= 0.5 * energy[keep]).mean())
    return out


def measure(o, s, y, zones, refs):
    valid = s > 0
    g = p.grad(y.astype(float) / 255, p.SCALES["fine"])
    row = {}
    for j, (name, x, zone) in enumerate(
        (("O", o, "opt_private"), ("S", s, "sar_private"))
    ):
        result = distance(y, x, valid)
        result["near"] = int(result["within_5"] >= 0.95)
        result.update(private(g, refs["fine"], zones[zone], j))
        row.update({name + "_" + k: v for k, v in result.items()})
    row["mae_O_minus_S"] = row["O_mae"] - row["S_mae"]
    return row


def images(paths):
    o, s = p.sources(*paths[:2])
    pics = (o, s, *(rgb_y(f) for f in paths[2:]))
    if any(x.shape != (256, 256) or x.dtype != np.uint8 for x in pics):
        raise ValueError("Invalid QXS images")
    return pics


@torch.inference_mode()
def scene(paths, expected, loss, device):
    o, s, *ys = images(paths)
    grads = [
        loss.sobel(
            torch.as_tensor(x.astype(np.float32) / 255, device=device)[None, None]
        )[0, 0]
        .cpu()
        .numpy()
        for x in (o, s)
    ]
    actual = source.ownership(*grads, s > 0)["s_mass"]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)
    _, zones, refs, _ = p.evidence(o, s)
    return {k: measure(o, s, y, zones, refs) for k, y in zip(ARMS, ys)}


def preview(work, i, paths):
    o, s, c, y = images(paths)
    _, zones, _, _ = p.evidence(o, s)

    def mask(src, key):
        panel = cv2.cvtColor(src, cv2.COLOR_GRAY2BGR)
        panel[zones[key]] = (0, 190, 255)
        return panel

    def diff(x, z):
        return cv2.convertScaleAbs(cv2.absdiff(x, z), alpha=5)

    def tile(x, name):
        if x.ndim == 2:
            x = cv2.cvtColor(x, cv2.COLOR_GRAY2BGR)
        panel = cv2.copyMakeBorder(
            x, 28, 0, 0, 0, cv2.BORDER_CONSTANT, value=(36, 32, 29)
        )
        cv2.putText(
            panel,
            name,
            (8, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (242, 242, 242),
            1,
            cv2.LINE_AA,
        )
        return panel

    grid = np.vstack(
        [
            np.hstack([tile(x, n) for x, n in line])
            for line in [
                [(o, "Optical Y / " + i), (s, "SAR"), (c, "CDDFuse Y"), (y, "C0+D3 Y")],
                [
                    (mask(o, "opt_private"), "Optical private"),
                    (mask(s, "sar_private"), "SAR private"),
                    (diff(c, s), "5x |CDDFuse - SAR|"),
                    (diff(y, s), "5x |D3 - SAR|"),
                ],
                [
                    (diff(o, s), "5x |Optical - SAR|"),
                    (diff(c, y), "5x |CDDFuse - D3|"),
                    (diff(c, o), "5x |CDDFuse - Optical|"),
                    (diff(y, o), "5x |D3 - Optical|"),
                ],
            ]
        ]
    )
    dst = work / "examples" / (i + ".png")
    dst.parent.mkdir(exist_ok=True)
    if not cv2.imwrite(str(dst), grid):
        raise OSError(dst)


def paired(x, y):
    valid = np.isfinite(x) & np.isfinite(y)
    left, right = x[valid], y[valid]
    n = len(left)
    delta = right - left
    lo, hi = None, None
    if n > 1:
        # Bound the memory used by the per-scene bootstrap.
        rng = np.random.default_rng(42)
        means = np.concatenate(
            [delta[rng.integers(n, size=(100, n))].mean(1) for _ in range(20)]
        )
        lo, hi = np.quantile(means, [0.025, 0.975])
    return dict(
        n=n,
        control=left.mean() if n else None,
        D3=right.mean() if n else None,
        delta=delta.mean() if n else None,
        ci_low=lo,
        ci_high=hi,
        increases=int((delta > 0).sum()),
    )


def summarize(work, ids, data, files):
    keys = [k for k in data[0] if k not in ("scene", "arm", "band", "G_s_mass")]
    a.table(work / "by_scene.csv", data)
    matrix = np.array(
        [[[row[k] for k in keys] for row in data if row["arm"] == arm] for arm in ARMS],
        float,
    )
    mass = np.array([row["G_s_mass"] for row in data if row["arm"] == ARMS[0]])
    bands = np.array([band(x) for x in mass])
    changes, links, counts, examples = [], [], [], []
    lines = [
        "# E16 主导模态与互补结构诊断",
        "",
        "原版与 D3 逐景配对，按 SAR 最大梯度质量占比分组。灰度误差以 DN 计。私有边缘保留率以另一源为参照，缺失区域不计入均值。",
        "",
        "|分组|指标|共同景数|原版|D3|差值|95% 区间|",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    focus = {
        "O_mae",
        "S_mae",
        "O_within_5",
        "S_within_5",
        "O_retained",
        "S_retained",
        "O_increment",
        "S_increment",
        "S_overshoot",
        "SSIM_O",
        "SSIM_S",
        "MI",
        "SCD",
        "Nabf",
    }
    for group, label in LABELS.items():
        use = (bands == group) if group != "all" else np.ones(len(ids), bool)
        if not use.any():
            continue
        for j, name in enumerate(keys):
            x, y = matrix[:, use, j]
            stats = paired(x, y)
            changes.append(dict(group=group, metric=name, **stats))
            if name in focus and stats["n"]:
                interval = (
                    f"[{stats['ci_low']:.5f}, {stats['ci_high']:.5f}]"
                    if stats["n"] > 1
                    else "—"
                )
                lines.append(
                    f"|{label}|{name}|{stats['n']}|{stats['control']:.5f}|{stats['D3']:.5f}|{stats['delta']:+.5f}|{interval}|"
                )
            if group == "all":
                keep = np.isfinite(x) & np.isfinite(y)
                for which, v in zip((*ARMS, "D3-control"), (x, y, y - x)):
                    rho = None
                    if keep.sum() > 2 and np.ptp(v[keep]) and np.ptp(mass[keep]):
                        rho = float(spearmanr(mass[keep], v[keep])[0])
                    links.append(
                        dict(metric=name, arm=which, n=int(keep.sum()), rho=rho)
                    )
        for target, other in (("S", "O"), ("O", "S")):
            sim, near, ret = [
                matrix[:, use, keys.index(k)]
                for k in ("SSIM_" + target, target + "_near", other + "_retained")
            ]
            valid = np.isfinite(sim).all(0) & np.isfinite(ret).all(0)
            for j, arm in enumerate(ARMS):
                high = sim[j] > 0.99
                close = near[j] == 1
                counts.append(
                    dict(
                        group=group,
                        arm=arm,
                        target=target,
                        n=int(use.sum()),
                        ssim99=int(high.sum()),
                        near=int(close.sum()),
                        both=int((high & close).sum()),
                        private_common=int(valid.sum()),
                        near_with_private=int((close & valid).sum()),
                        near_and_other_below_half=int(
                            (close & valid & (ret[j] < 0.5)).sum()
                        ),
                    )
                )
        if group != "all":
            # Same scenes for both methods. Choose by inputs alone, before examining outcomes.
            order = np.flatnonzero(use)
            order = order[np.argsort(mass[order], kind="stable")]
            for ix in sorted(
                {int(order[round((len(order) - 1) * q)]) for q in (0.1, 0.5, 0.9)}
            ):
                i = ids[ix]
                preview(work, i, files[i])
                examples.append(
                    dict(
                        group=group,
                        scene=i,
                        G_s_mass=mass[ix],
                        file="examples/" + i + ".png",
                    )
                )
    for name, records in (
        ("paired", changes),
        ("associations", links),
        ("dominance", counts),
        ("examples", examples),
    ):
        a.table(work / (name + ".csv"), records)
    lines += [
        "",
        "## 近似单源与另一源边缘保留",
        "",
        "近似单源指至少 95% 的有效像素与该源相差不超过 5 DN。最后一列只在另一源有足够私有边缘时统计。",
        "",
        "|分组|方法|参照源|总景数|SSIM>0.99|近似单源|两者同时|近似且对侧可测|其中对侧保留率<50%|",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for t in counts:
        lines.append(
            "|"
            + LABELS[t["group"]]
            + "|"
            + "|".join(
                str(t[n])
                for n in (
                    "arm",
                    "target",
                    "n",
                    "ssim99",
                    "near",
                    "both",
                    "near_with_private",
                    "near_and_other_below_half",
                )
            )
            + "|"
        )
    lines += ["", "## 按输入梯度占比分层选景", ""]
    for t in examples:
        lines.append(f"- [{LABELS[t['group']]} · {t['scene']}]({t['file']})")
    lines += [
        "",
        "高相似性、近似单源和私有边缘缺失均为成图统计，不能证明模型直接复制输入。分层仅作探索性分析。",
    ]
    (work / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def evaluate(work, plan, files, mass, scores, device):
    token = a.digest(plan)
    save_once(work / "plan.json", plan)
    loss = d.FP32Losses().to(device)
    data = []
    for j, i in enumerate(plan["ids"], 1):
        cache = work / "cache" / (i + ".json")
        cache.parent.mkdir(exist_ok=True)
        if not cache.exists():
            result = scene(files[i], mass[i], loss, device)
            save_once(
                cache, dict(token=token, scene=i, rows=result, digest=a.digest(result))
            )
        item = p.read(cache)
        if (item["token"], item["scene"], item["digest"]) != (
            token,
            i,
            a.digest(item["rows"]),
        ):
            raise ValueError("Wrong cache " + i)
        for k in ARMS:
            data.append(
                dict(
                    scene=i,
                    arm=k,
                    band=band(mass[i]),
                    G_s_mass=mass[i],
                    **scores[k, i],
                    **item["rows"][k],
                )
            )
        if j == 1 or j % 100 == 0:
            print(j, len(plan["ids"]), flush=True)
    summarize(work, plan["ids"], data, files)
    for i, paths in files.items():
        if [p.sha(f) for f in paths] != plan["input_hashes"][i]:
            raise ValueError("Input changed " + i)
    artifacts = {
        f.relative_to(work).as_posix(): p.sha(f)
        for f in work.rglob("*")
        if f.is_file() and f.name != "run_metadata.json"
    }
    p.write(
        work / "run_metadata.json",
        dict(
            protocol=token,
            artifacts=artifacts,
            metric_profile="paper",
            output_policy=plan["output_policy"],
            checkpoints=plan["checkpoints"],
            split_manifest_sha256=p.SPLIT_SHA,
            scoring_input="cv2.COLOR_BGR2YCrCb[:,:,0]",
            reused=str(TEST),
            device=plan["device"],
        ),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["check", "smoke", "all"])
    cli.add_argument("--device", choices=["cuda"], required=True)
    cli.add_argument("--metric-profile", choices=["paper"], required=True)
    args = cli.parse_args()
    configure()
    device = d.cuda_device(args.device)
    smoke = args.mode == "smoke"
    plan, files, mass, scores = protocol(device, smoke)
    token = a.digest(plan)
    out = (
        Path("tmp") / ("dominance_" + uuid4().hex[:10]) if smoke else ROOT / token[:12]
    )
    print("Archive only", device, len(files), out, flush=True)
    if args.mode == "check":
        return
    if not out.exists():
        work = out.with_name("." + out.name + "-pending")
        evaluate(work, plan, files, mass, scores, device)
        work.rename(out)
    metadata = out / "run_metadata.json"
    meta = p.read(metadata)
    if meta["protocol"] != token or p.read(out / "plan.json") != plan:
        raise ValueError("Protocol mismatch")
    for f, h in meta["artifacts"].items():
        verified(out / f, h)
    if not smoke:
        group = "QXS-E16-DOMINANCE-" + token[:12]
        d.register_many(
            [
                dict(
                    id=group + "-" + k,
                    comparable_group=group,
                    task="diagnostic",
                    status="source_audit_complete",
                    method="E16 dominance " + k,
                    dataset="QXS-SAROPT",
                    split="test",
                    offset=0,
                    sample_count=len(files),
                    split_manifest=p.MANIFEST.as_posix(),
                    split_manifest_sha256=p.SPLIT_SHA,
                    metadata_path=metadata.as_posix(),
                    result_dir=out.as_posix(),
                    raw_metrics=(out / "by_scene.csv").as_posix(),
                    metrics={},
                    metric_profile="paper",
                    output_policy=plan["output_policy"],
                    **plan["checkpoints"][k],
                )
                for k in ARMS
            ]
        )
    print("OK", out / "report.md")


if __name__ == "__main__":
    main()
