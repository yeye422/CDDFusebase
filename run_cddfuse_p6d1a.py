"""Frozen P6-D1-A: inspect source targets, not trained S2-S5 models."""

import argparse
import csv
from pathlib import Path
from uuid import uuid4
import numpy as np
import torch
import cddfuse_p6d1_targets as target
import run_cddfuse_p6a as old
from run_cddfuse_p6a import a, b, p, d, exp, train, audit, save_once
from run_cddfuse_p6a2 import configure

ROOT = Path("test_result/cddfuse_p6d1a_v1")
D0 = Path("test_result/cddfuse_p6d0_v1/44737607ca25")
P6 = Path("models/cddfuse_p6a2_v1/000e57b2d26c/protocol.json")
GRID = (0.0, 0.35, 0.45, 0.55, 0.65, 0.8, 1.0, 1.3, 1.8, 2.5)
ARMS = ("S0", "S1", "S2", "S3", "S4pre", "S4", "S5")
IMAGES = ("max", "mean", "raw", "blur", "relative")
PAIR = [(k, "relative") for k in IMAGES[:-1]]


def plan(device, smoke=False):
    meta = p.read(D0 / "run_metadata.json")
    m = p.read(p.MANIFEST)
    previous = p.read(P6)
    if (
        p.sha(p.MANIFEST) != p.SPLIT_SHA
        or meta["split_manifest_sha256"] != p.SPLIT_SHA
        or p.sha(p.CKPT) != p.CKPT_SHA
        or a.digest(previous)[:12] != "000e57b2d26c"
    ):
        raise ValueError("Unexpected parent archive")
    data = {}
    for k in ("train", "val"):
        file = D0 / (k + ".csv")
        if p.sha(file) != meta["artifacts"][file.name]:
            raise ValueError("D0 changed")
        with file.open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        if [r["scene"] for r in rows] != m["splits"][k]:
            raise ValueError("Split drift")
        data.update(
            {
                r["scene"]: (float(r["G_s_mass"]), float(r["target_incompatible"]))
                for r in rows
            }
        )
    pool = m["splits"]["train"]
    median = np.median([data[i] for i in pool], axis=0)
    strata = {
        i: "".join("H" if x >= y else "L" for x, y in zip(v, median))
        for i, v in data.items()
    }
    rng = np.random.default_rng(20261220)
    cal = []
    for label in ("LL", "LH", "HL", "HH"):
        cal.extend(
            rng.choice(
                [i for i in pool if strata[i] == label], 4, replace=False
            ).tolist()
        )
    ids = previous["dev"]
    if (
        len(set(ids)) != 64
        or not set(ids) <= set(m["splits"]["val"])
        or set(ids) & set(previous["confirm"])
    ):
        raise ValueError("Development split mismatch")
    if smoke:
        ids = cal = ["4666"]
    inputs = {i: [p.sha(f) for f in p.image_pair(m, i)] for i in ids + cal}
    files = [
        __file__,
        target.__file__,
        old.__file__,
        a.__file__,
        b.__file__,
        d.__file__,
        p.__file__,
        exp.exp.__file__,
        audit.__file__,
        d.probe.__file__,
        "net.py",
        "train_OS.py",
        "test_OS.py",
        "utils/Evaluator.py",
        "utils/loss.py",
        "run_dcfd_frozen.py",
        "run_e2_aspr_pilot.py",
        "diagnose_lwpd_e2_gate_causality.py",
    ]
    return m, dict(
        cal=cal,
        ids=ids,
        inputs=inputs,
        strata={i: strata[i] for i in inputs},
        medians=median.tolist(),
        anchor=p.CKPT_SHA,
        manifest=p.SPLIT_SHA,
        prior_pilot=previous["pilot"],
        device=d.device_identity(device),
        code={Path(f).name: p.sha(f) for f in files},
        smoke=smoke,
        metric_profile="paper",
        output_policy="saved_rgb_uint8_then_y",
    )


def inputs(m, i, spec, device):
    pair = p.image_pair(m, i)
    if spec["inputs"][i] != [p.sha(f) for f in pair]:
        raise ValueError("Input changed")
    _, s, col, (o, x) = d.source_pair(pair, device)
    info, private = a.layout(col[:, :, 0], s)
    return pair, s, col, o, x, list(a.probes(s, info, private))


def blur(t, sigma):
    if not sigma:
        return t["teacher"]
    return torch.where(t["valid"], b.gaussian(t["teacher"], sigma), t["teacher"])


def images(o, x, sobel, sigma):
    rel = target.targets(o, x, sobel)
    raw = target.targets(o, x, sobel, relative=False)
    return (
        dict(
            max=rel["ti"],
            mean=rel["anchor"],
            raw=raw["teacher"],
            blur=blur(raw, sigma),
            relative=rel["teacher"],
        ),
        rel,
        raw,
    )


def calibrate(m, spec, losses, device):
    rows = []
    for i in spec["cal"]:
        _, _, _, o, x, probes = inputs(m, i, spec, device)

        def panel(s):
            t = target.targets(o, s, losses.sobel)
            raw = target.targets(o, s, losses.sobel, relative=False)
            return torch.cat([t["teacher"]] + [blur(raw, v) for v in GRID])

        ref = panel(x)
        gains = []
        for _, sp, dx, _ in b.perturb(x, probes, True):
            gains.append(
                ((panel(sp) - ref).square().flatten(1).sum(1) / float((dx**2).sum()))
                .sqrt()
                .cpu()
                .numpy()
            )
        if gains:
            rows.append(dict(scene=i, gains=np.mean(gains, 0).tolist()))
    if len(rows) < (1 if spec["smoke"] else 12):
        raise ValueError("Insufficient grain calibration")
    mean = np.mean([r["gains"] for r in rows], 0)
    return dict(
        rows=rows,
        grid=list(GRID),
        relative=mean[0],
        gaussian=mean[1:].tolist(),
        sigma=GRID[np.argmin(abs(mean[1:] - mean[0]))],
    )


def conflicts(o, x, f, t, losses):
    results = []
    y = f.detach().clone().requires_grad_(True)
    grad = lambda term: torch.autograd.grad(term, y, retain_graph=True)[0]
    for arm in ARMS:
        if arm == "S1":
            total, parts, diag = exp.exp.compute_loss(
                o, x, y, (x > 0).float(), losses, "R5"
            )
            gi = grad(parts["intensity"]) * diag["weight_I"]
            gs = grad(total) - gi
        else:
            total, li, lg = target.fusion_loss(arm, y, t, losses.sobel)
            gi, gs = grad(li), 10 * grad(lg)
        torch.testing.assert_close(gi + gs, grad(total), atol=1e-7, rtol=1e-4)
        ni, ng = float(gi.norm()), float(gs.norm())
        dot = float((gi * gs).sum())
        mask = (gi != 0) & (gs != 0)
        results.append(
            dict(
                arm=arm,
                intensity_norm=ni,
                structure_norm=ng,
                dot=dot,
                cosine=dot / (ni * ng) if ni * ng > 0 else None,
                opposing_fraction=(
                    float(((gi * gs) < 0)[mask].float().mean()) if mask.any() else None
                ),
                total_norm=float((gi + gs).norm()),
            )
        )
    return results


def scene(folder, models, m, i, spec, sigma, device, losses):
    pair, s, col, o, x, probes = inputs(m, i, spec, device)
    render = lambda sp: images(o, sp, losses.sobel, sigma)
    ref, t, raw = render(x)
    with torch.no_grad():
        anchor = a.forward_variant(models, "original", o, x)[0]
    conflict = conflicts(o, x, anchor, t, losses)
    core = t["core"]

    def mean(z):
        return float(z[core].float().mean()) if core.any() else None

    sel = {}
    for label, v in [("raw", raw), ("relative", t)]:
        sel[label + "_sar"] = mean(v["take_s"])
        sel[label + "_ties"] = mean(v["tie"])
        sel[label + "_strength"] = mean(v["selected"])
        sel[label + "_projection_error"] = mean((v["selected"] - v["gt"]).abs())
    pairs = {
        "S0": (t["ti"], t["tg"]),
        "S2": (t["teacher"], t["tg"]),
        "S4pre": (t["ti"], t["selected"]),
        "S4": (t["ti"], t["gt"]),
        "S5": (t["teacher"], t["gt"]),
    }
    for arm, (ti, tg) in pairs.items():
        gap = (losses.sobel(ti) - tg).abs()
        sel[arm + "_gap"] = mean(gap)
        sel[arm + "_incompatible"] = mean((gap > 0.05) & (gap > 0.25 * tg))
    if (sel["S5_gap"] or 0) > 1e-5:
        raise ArithmeticError("Target mismatch")
    source = (col[:, :, 0], s, audit.source_masks(col[:, :, 0], s))
    scored = {}
    for k, y in ref.items():
        row = old.score(folder / (k + ".png"), y, col, pair, source, device)
        row["extra"].update(
            strength=mean(losses.sobel(y)),
            sat=mean((y <= 0.5 / 255) | (y >= 1 - 0.5 / 255)),
        )
        scored[k] = row
    trials = []
    for tag, sp, dx, roi in b.perturb(x, probes):
        altered, pert, _ = render(sp)
        e = (dx**2).sum()
        for k, y in altered.items():
            delta = a.array(y - ref[k])
            trials.append(
                dict(
                    scene=i,
                    method=k,
                    **tag,
                    gain=float(np.sqrt((delta**2).sum() / e)),
                    proj=float((delta * dx).sum() / e),
                    outside=float(np.sqrt((delta[~roi] ** 2).sum() / e)),
                    flip=(
                        float((pert["take_s"] != t["take_s"]).float().mean())
                        if k == "relative"
                        else None
                    ),
                )
            )
    return dict(scene=i, selection=sel, conflict=conflict, scored=scored, trials=trials)


def paired(left, right):
    mat = np.asarray([left, right], float).T
    mat = mat[np.isfinite(mat).all(1)]
    n = len(mat)
    x, y = mat.T
    z = y - x
    lo, hi = (
        np.quantile(
            z[np.random.default_rng(42).integers(n, size=(2000, n))].mean(1),
            [0.025, 0.975],
        )
        if n > 1
        else (None, None)
    )
    return dict(
        n=n,
        before=x.mean() if n else None,
        after=y.mean() if n else None,
        delta=z.mean() if n else None,
        ci_low=lo,
        ci_high=hi,
    )


def report(work, spec, records):
    ids = spec["ids"]
    names = tuple(records[0]["scored"]["max"]["extra"])
    results = {
        k: [
            (v["scores"], [v["extra"][n] for n in names], ())
            for v in [r["scored"][k] for r in records]
        ]
        for k in IMAGES
    }
    scores = d.summarize(
        work, ids, results, PAIR, diagnostic_fields=(), source_metrics=names
    )
    p.write(work / "registry_metrics.json", scores)
    a.table(
        work / "target_stats.csv",
        [
            dict(scene=r["scene"], stratum=spec["strata"][r["scene"]], **r["selection"])
            for r in records
        ],
    )
    a.table(
        work / "conflict.csv",
        [dict(scene=r["scene"], **v) for r in records for v in r["conflict"]],
    )
    trials = [v for r in records for v in r["trials"]]
    a.table(work / "trials.csv", trials)
    by_scene = {}
    for row in trials:
        idx = (row["scene"], row["method"], row["kind"], row["scale"])
        by_scene.setdefault(idx, []).append(row)
    rows = []
    for dose in (1.0, 0.5):
        for kind in b.PROBES:
            for metric in ["gain", "proj", "outside"]:

                def get(i, k):
                    items = by_scene.get((i, k, kind, dose))
                    return np.mean([v[metric] for v in items]) if items else None

                for k, _ in PAIR:
                    comp = paired(
                        [get(i, k) for i in ids], [get(i, "relative") for i in ids]
                    )
                    rows.append(
                        dict(
                            control=k,
                            candidate="relative",
                            kind=kind,
                            scale=dose,
                            metric=metric,
                            **comp,
                        )
                    )
    a.table(work / "probe_summary.csv", rows)
    grouped = []
    for label in ("all", "LL", "LH", "HL", "HH", "outside_pilot"):
        part = [
            r
            for r in records
            if label == "all"
            or spec["strata"][r["scene"]] == label
            or (label == "outside_pilot" and r["scene"] not in spec["prior_pilot"])
        ]
        if not part:
            continue
        for j, arm in enumerate(ARMS[1:], 1):
            for metric in ("cosine", "opposing_fraction", "total_norm"):
                grouped.append(
                    dict(
                        stratum=label,
                        control="S0",
                        candidate=arm,
                        metric=metric,
                        **paired(
                            [r["conflict"][0][metric] for r in part],
                            [r["conflict"][j][metric] for r in part],
                        ),
                    )
                )
        for k, _ in PAIR:
            for metric in (
                "strength",
                "sat",
                "flat_excess",
                "sar_private_S_projection",
                "sar_private_S_overshoot",
                "sar_private_S_alignment",
                "SSIM_O",
                "Qabf",
                "Nabf",
                "MI",
                "VIF",
                "MS_SSIM",
                "SCD",
            ):

                def vals(key):
                    items = [r["scored"][key] for r in part]
                    return [
                        (
                            item["scores"][d.METRICS.index(metric)]
                            if metric in d.METRICS
                            else item["extra"][metric]
                        )
                        for item in items
                    ]

                grouped.append(
                    dict(
                        stratum=label,
                        control=k,
                        candidate="relative",
                        metric=metric,
                        **paired(vals(k), vals("relative")),
                    )
                )
    a.table(work / "stratified.csv", grouped)
    lines = [
        "# P6-D1-A 训练目标筛选",
        "",
        "下表仅评价源图生成的目标，不代表模型训练成绩。",
        "",
        "|目标|MI|Qabf|Nabf|VIF|MS-SSIM|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, v in scores.items():
        lines.append(
            f"|{k}|"
            + "|".join(
                f"{v[h]:.5f}" if h in v else "—"
                for h in ["MI", "Qabf", "Nabf", "VIF", "MS_SSIM"]
            )
            + "|"
        )
    lines.extend(
        [
            "",
            "|监督|有效景|平均余弦|负内积景数|相对 S0 余弦差|",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for j, arm in enumerate(ARMS):
        c = paired(
            [r["conflict"][0]["cosine"] for r in records],
            [r["conflict"][j]["cosine"] for r in records],
        )
        neg = sum(r["conflict"][j]["dot"] < 0 for r in records)
        lines.append(f"|{arm}|{c['n']}|{c['after']}|{neg}|{c['delta']}|")
    flags = []
    for row in rows:
        if (
            row["control"] == "blur"
            and row["metric"] == "gain"
            and row["kind"] == "grain"
        ):
            ok = (
                row["n"] >= 48
                and row["before"] > 1e-8
                and abs(row["delta"] / row["before"]) <= 0.05
            )
            flags.append(ok)
            lines.append(
                f"\n颗粒剂量 {row['scale']}，平滑对照 {row['before']}，相对选源 {row['after']}，有效景 {row['n']}。"
            )
    lines.append(
        "\n两档颗粒匹配通过。仍需检查点线投影及私有边保持。"
        if all(flags)
        else "\n匹配条件不足，不得宣称选择性优于等强度平滑。"
    )
    (work / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def run(mode, device):
    smoke = mode == "smoke"
    m, spec = plan(device, smoke)
    token = a.digest(spec)
    out = ROOT / ("smoke_" + uuid4().hex[:10] if smoke else token[:12])
    print(out, "cal", len(spec["cal"]), "dev", len(spec["ids"]), flush=True)
    models = train.build_models(device, "old_baseline")
    train.load_model_weights(models, d.load_state(p.CKPT))
    for module in models.values():
        module.eval().requires_grad_(False)
    if mode == "check":
        return
    if not out.exists():
        work = out.with_name("." + out.name + "-pending")
        save_once(work / "plan.json", spec)
        losses = d.FP32Losses().to(device)
        lock = work / "calibration.json"
        if not lock.exists():
            save_once(lock, calibrate(m, spec, losses, device))
        sigma = p.read(lock)["sigma"]
        print("sigma", sigma, flush=True)
        for k in IMAGES:
            (work / k / "rgb").mkdir(parents=True, exist_ok=True)
        records = []
        for j, i in enumerate(spec["ids"], 1):
            folder = work / "cache" / i
            if not folder.exists():
                temp = p.stage_dir(folder)
                result = scene(temp, models, m, i, spec, sigma, device, losses)
                p.write(
                    temp / "record.json",
                    dict(token=token, calibration=p.sha(lock), **result),
                )
                temp.rename(folder)
            row = p.read(folder / "record.json")
            if (row["token"], row["calibration"], row["scene"]) != (
                token,
                p.sha(lock),
                i,
            ):
                raise ValueError("Invalid cache")
            for k in IMAGES:
                path = work / k / "rgb" / (i + ".png")
                if not path.exists():
                    p.atomic_rgb(path, (folder / (k + ".png")).read_bytes())
                if p.sha(path) != row["scored"][k]["rgb"]:
                    raise ValueError("RGB changed")
            records.append(row)
            print(j, i, flush=True)
        report(work, spec, records)
        manifest = work / "selected_split_manifest.json"
        p.write(manifest, old.selected(m, "val", spec["ids"]))
        artifacts = {
            f.relative_to(work).as_posix(): p.sha(f)
            for f in work.rglob("*")
            if f.is_file() and f.name != "run_metadata.json"
        }
        p.write(
            work / "run_metadata.json",
            dict(
                protocol=token,
                checkpoint=p.CKPT.as_posix(),
                checkpoint_sha256=p.CKPT_SHA,
                role="frozen output for loss conflicts only; scored images are source targets",
                metric_profile="paper",
                output_policy=spec["output_policy"],
                manifest_sha256=p.sha(manifest),
                artifacts=artifacts,
            ),
        )
        work.rename(out)
    if not smoke:
        metadata = out / "run_metadata.json"
        meta = p.read(metadata)
        if meta["protocol"] != token or any(
            p.sha(out / n) != h for n, h in meta["artifacts"].items()
        ):
            raise ValueError("Changed result")
        scores = out / "registry_metrics.json"
        entries = []
        for k, v in p.read(scores).items():
            item = old.entry(
                "QXS-P6D1A-" + token[:12],
                k,
                "val",
                p.CKPT,
                out / "selected_split_manifest.json",
                out / k,
                metadata,
                out / k / "metrics.csv",
                len(spec["ids"]),
            )
            item.update(
                method="P6-D1-A target " + k,
                metrics=v,
                metric_profile="paper",
                output_policy=spec["output_policy"],
                metric_source=dict(
                    type="json_paths",
                    path=scores.as_posix(),
                    paths={h: [k, h] for h in v},
                ),
            )
            entries.append(item)
        d.register_many(entries)
    print((out / "report.md").read_text(encoding="utf8"))
    print("OK", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["check", "smoke", "all"])
    parser.add_argument("--device", required=True, choices=["cuda"])
    parser.add_argument("--metric-profile", required=True, choices=["paper"])
    cli = parser.parse_args()
    configure()
    run(cli.mode, d.cuda_device(cli.device))
