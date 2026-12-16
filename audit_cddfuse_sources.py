"""Archive-only source attribution: E5-E7, R0/R1/R3/R5, no model inference."""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4
import cv2
import numpy as np
import torch
import run_cddfuse_ratio_p4d2_resume as exp
from run_cddfuse_conditional_p1 import sha, read, write, rows
from utils.Evaluator import PaperEvaluator as E

p = exp.d.p
ROOT = Path("test_result/cddfuse_source_audit_v1")
EPOCHS = (5, 6, 7)
CONTROLS = ("optical", "sar_color", "average")
METHODS = (*exp.ARMS, *CONTROLS)
PAPER = tuple(E.METRIC_NAMES)
MAIN = ("EN", "MI", "SCD", "Qabf", "Nabf", "VIF", "MS_SSIM")
SHORT = (
    "MI_O",
    "MI_S",
    "SSIM_O",
    "SSIM_S",
    "CC_O",
    "CC_S",
    "near_S",
    "near_O",
    "HF_S",
    "HF_O",
    "flat_excess",
)
SEED = 20261216


def plan():
    recipe = read(exp.ROOT / "protocol.json")
    if (
        hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
        != exp.LOCK
        or sha(p.MANIFEST) != p.SPLIT_SHA
    ):
        raise ValueError("Wrong R series protocol")
    folds = recipe["cohorts"]
    m = read(p.MANIFEST)
    if set(folds["dev"]) & set(folds["confirm"]) or any(
        len(set(v)) != 160 or len(v) != 160 or not set(v) <= set(m["splits"]["val"])
        for v in folds.values()
    ):
        raise ValueError("Expected disjoint validation cohorts")
    files = {}
    for z, ids in folds.items():
        for epoch in EPOCHS:
            path = exp.DEST / f"e{epoch}_{z}"
            meta = read(path / "run_metadata.json")
            if (
                meta["protocol"] != exp.LOCK
                or meta["epoch"] != epoch
                or meta["cohort"] != z
                or meta["metric_profile"] != "paper"
                or meta["output_policy"] != "saved_rgb_uint8_then_y"
                or read(path / "selected_split_manifest.json")["splits"]["val"] != ids
            ):
                raise ValueError(f"Unexpected group {path}")
            files[str(path)] = sha(path / "run_metadata.json")
            for arm in exp.ARMS:
                ckpt = exp.d.ckpt(exp.ROOT, arm, epoch)
                if sha(ckpt) != meta["checkpoint_hashes"][arm]:
                    raise ValueError(str(ckpt))
                raw = path / arm / "metrics.csv"
                files[str(raw)] = sha(raw)
    spec = dict(
        parent=exp.LOCK,
        manifest=p.SPLIT_SHA,
        cohorts=folds,
        archive=files,
        seed=SEED,
        sources={
            Path(f).name: sha(f) for f in (__file__, p.__file__, "utils/Evaluator.py")
        },
        thresholds=[0.01, 0.02, 0.03],
        sigma=1.2,
        valid="SAR>0; 11x11 erosion for structure",
        controls=CONTROLS,
        metric_profile="paper",
        output_policy="saved_rgb_uint8_then_y",
    )
    return (
        m,
        spec,
        hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest(),
    )


def load_scores(epoch, z, arm, ids):
    path = exp.DEST / f"e{epoch}_{z}" / arm / "metrics.csv"
    with path.open(encoding="utf-8-sig") as stream:
        data = [v for v in csv.DictReader(stream) if v["image"].isdigit()]
    if [v["image"] for v in data] != ids:
        raise ValueError("Metric row mismatch " + str(path))
    return {v["image"]: {k: float(v[k] or "nan") for k in PAPER} for v in data}


def highpass(x):
    y = x.astype(np.float64) / 255.0
    return y - cv2.GaussianBlur(y, (0, 0), 1.2)


def corr(a, b):
    if a.size < 32 or a.std() < 1e-10 or b.std() < 1e-10:
        return np.nan
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def source_masks(o, s):
    valid, zones, refs, stats = p.evidence(o, s)
    flat = valid.copy()
    if stats:
        for _, _, g in refs["coarse"]:
            flat &= g <= np.quantile(g[valid], 0.40)
        # Exclude locally prominent scattering points and their immediate neighbors.
        flat &= (
            cv2.dilate(
                (s >= np.quantile(s[valid], 0.98)).astype(np.uint8),
                np.ones((3, 3), np.uint8),
            )
            == 0
        )
    else:
        flat[:] = False
    return valid, zones, refs, flat


def diagnose(o, s, f, ctx, raw, device):
    valid, zones, refs, flat = ctx
    y = f.astype(float) / 255.0
    out = dict(raw)
    # Whole-frame source terms use the exact legacy definitions.
    for name, src in (("O", o), ("S", s)):
        out["MI_" + name] = E._mutual_information_bits(src, f)
        out["SSIM_" + name] = E._ssim_pair(src, f)
        out["CC_" + name] = corr(src, f)
        out["HF_" + name] = corr(highpass(src)[valid], highpass(f)[valid])
    np.testing.assert_allclose(
        [out["MI_O"] + out["MI_S"], 0.5 * (out["SSIM_O"] + out["SSIM_S"])],
        [raw["MI"], raw["SSIM"]],
        rtol=0,
        atol=1e-6,
    )
    # Both copy-distance tests use the identical SAR support on the saved Y.
    x = torch.as_tensor(np.stack([o, s, f]), device=device, dtype=torch.float64) / 255.0
    keep = x[1] > 0
    maes = (x[:2] - x[2]).abs()[:, keep].mean(1).cpu().tolist()
    for name, v in zip(("O", "S"), maes):
        out["MAE_" + name] = v
        for label, threshold in (("near_", 0.02), ("near01_", 0.01), ("near03_", 0.03)):
            out[label + name] = float(v < threshold) if np.isfinite(v) else np.nan
    out["high_HF_S"] = float(out["HF_S"] > 0.95) if np.isfinite(out["HF_S"]) else np.nan
    out["flat_excess"] = (
        float(np.maximum(abs(highpass(f)) - abs(highpass(o)), 0)[flat].mean())
        if flat.sum() >= 32
        else np.nan
    )
    for scale, zone, ref in (
        ("coarse", "shared", 0),
        ("coarse", "shared", 1),
        ("fine", "opt_private", 0),
        ("fine", "sar_private", 1),
    ):
        g = p.grad(y, p.SCALES[scale])
        vals = p.region_values(g, g, refs[scale], zones[zone], ref)
        prefix = zone + "_" + ("O" if ref == 0 else "S")
        for j, label in [(2, "projection"), (3, "alignment"), (6, "overshoot")]:
            out[prefix + "_" + label] = vals[j] if vals[j] is not None else np.nan
    return out


def scene(work, m, z, i, archive, device):
    op, sp = p.image_pair(m, i)
    optical = cv2.imread(str(op))
    s = cv2.imread(str(sp), cv2.IMREAD_GRAYSCALE)
    if optical is None or s is None or s.shape != optical.shape[:2]:
        raise ValueError(i)
    color = cv2.cvtColor(optical, cv2.COLOR_BGR2YCrCb)
    o = color[:, :, 0].copy()
    ctx = source_masks(o, s)
    controls = {"optical": optical, "sar_color": None, "average": None}
    for k, y in [("sar_color", s), ("average", cv2.addWeighted(o, 0.5, s, 0.5, 0))]:
        cc = color.copy()
        cc[:, :, 0] = y
        controls[k] = cv2.cvtColor(cc, cv2.COLOR_YCrCb2BGR)
    results, files = {}, []
    for k, bgr in controls.items():
        path = work / "controls" / k / f"{i}.png"
        if not cv2.imwrite(str(path), bgr):
            raise ValueError(str(path))
    for epoch in EPOCHS:
        for k in METHODS:
            if k in CONTROLS and epoch != 5:
                results[epoch, k] = results[5, k]
                continue
            path = (
                work / "controls" / k
                if k in CONTROLS
                else exp.DEST / "direct_rgb" / f"e{epoch}_{z}" / k / "rgb"
            ) / f"{i}.png"
            img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if img is None or img.dtype != np.uint8 or img.shape != optical.shape:
                raise ValueError(str(path))
            f = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)[:, :, 0]
            raw = (
                dict(zip(PAPER, E.metric_vector(f, o, s)))
                if k in CONTROLS
                else archive[epoch, k][i]
            )
            results[epoch, k] = diagnose(o, s, f, ctx, raw, device)
            files.append((i, epoch if k not in CONTROLS else "all", k, sha(path)))
    return (
        i,
        results,
        files,
        (i, sha(op), sha(sp), int(ctx[0].sum()), int(ctx[3].sum())),
    )


def summarize(work, ids, data):
    labels = list(data[ids[0]][5, "R0"])
    bands = np.array([int(i) < 12000 for i in ids])
    groups = {"all": np.ones(len(ids), bool), "lt12000": bands, "ge12000": ~bands}
    rng = np.random.default_rng(SEED)
    tables, paired, events, counts = [], [], [], []
    for epoch in EPOCHS:
        folder = work / f"e{epoch}"
        folder.mkdir()
        x = np.array(
            [
                [[data[i][epoch, k][key] for key in labels] for i in ids]
                for k in METHODS
            ],
            float,
        )
        common = np.isfinite(x).all(0)
        means = {}
        for j, k in enumerate(METHODS):
            rows(
                folder / (k + ".csv"),
                ("image", *labels),
                ((i, *v) for i, v in zip(ids, x[j])),
            )
            means[k] = {}
            for band, subset in groups.items():
                if not subset.any():
                    continue
                record = {}
                for col, key in enumerate(labels):
                    vals = x[j, subset & common[:, col], col]
                    record[key] = float(vals.mean()) if len(vals) else None
                    if j == 0:
                        counts.append((epoch, band, key, len(vals), int(subset.sum())))
                tables.append((epoch, band, k, record))
                if band == "all":
                    means[k] = {key: v for key, v in record.items() if v is not None}
        write(folder / "registry_metrics.json", means)
        write(
            folder / "excluded_scene_ids.json",
            {
                key: [i for i, ok in zip(ids, common[:, j]) if not ok]
                for j, key in enumerate(labels)
            },
        )
        for ref, arm in [(0, 1), (0, 2), (0, 3), (2, 3)]:
            diff = x[arm] - x[ref]
            for band, subset in groups.items():
                if not subset.any():
                    continue
                for j, key in enumerate(labels):
                    v = diff[subset & common[:, j], j]
                    n = len(v)
                    ci = (
                        np.quantile(
                            v[rng.integers(n, size=(2000, n))].mean(1), [0.025, 0.975]
                        )
                        if n > 1
                        else (None, None)
                    )
                    paired.append(
                        (
                            epoch,
                            band,
                            METHODS[ref],
                            METHODS[arm],
                            key,
                            n,
                            v.mean() if n else None,
                            *ci,
                            int((v > 1e-10).sum()),
                            int((v < -1e-10).sum()),
                        )
                    )
                mi, mo, ms, so, ss = [
                    diff[:, labels.index(key)]
                    for key in ("MI", "MI_O", "MI_S", "SSIM_O", "SSIM_S")
                ]
                ok = subset & common[
                    :,
                    [
                        labels.index(key)
                        for key in ("MI", "MI_O", "MI_S", "SSIM_O", "SSIM_S")
                    ],
                ].all(1)
                down = ok & (mi < 0)
                trade = down & (mo > 0) & (ms < 0)
                events.append(
                    (
                        epoch,
                        band,
                        METHODS[ref],
                        METHODS[arm],
                        ok.sum(),
                        down.sum(),
                        trade.sum(),
                        (trade & (so > 0)).sum(),
                        (down & (mo < 0) & (ms < 0)).sum(),
                        (ok & (so > 0) & (ss > 0)).sum(),
                    )
                )
    for fn, columns in [
        ("overview", MAIN),
        ("source_summary", SHORT),
        (
            "structure",
            (
                "flat_excess",
                "high_HF_S",
                "HF_S",
                "sar_private_S_projection",
                "sar_private_S_alignment",
                "sar_private_S_overshoot",
                "opt_private_O_projection",
                "opt_private_O_alignment",
                "shared_O_projection",
                "shared_S_projection",
            ),
        ),
        ("all_metrics", labels),
    ]:
        rows(
            work / (fn + ".csv"),
            ("epoch", "band", "method", *columns),
            ((e, b, k, *(v[key] for key in columns)) for e, b, k, v in tables),
        )
    rows(
        work / "paired.csv",
        (
            "epoch",
            "band",
            "reference",
            "candidate",
            "metric",
            "n",
            "delta",
            "ci_low",
            "ci_high",
            "up",
            "down",
        ),
        paired,
    )
    rows(
        work / "mi_attribution.csv",
        (
            "epoch",
            "band",
            "reference",
            "candidate",
            "n",
            "MI_down",
            "MI_down_O_up_S_down",
            "also_SSIM_O_up",
            "MI_down_both_sources_down",
            "both_SSIM_up",
        ),
        events,
    )
    rows(work / "counts.csv", ("epoch", "band", "metric", "common_n", "total"), counts)


def register(output, token, z):
    entries = []
    custom = output / "selected_split_manifest.json"
    meta = read(output / "run_metadata.json")
    if (
        meta["token"] != token
        or meta["cohort"] != z
        or meta["manifest_sha256"] != sha(custom)
    ):
        raise ValueError("Output identity mismatch")
    for e in EPOCHS:
        scores = output / f"e{e}" / "registry_metrics.json"
        group = f"QXS-SOURCE-AUDIT-{token}-{z.upper()}-E{e}"
        for k, values in read(scores).items():
            entry = dict(
                id=group + "-" + k,
                comparable_group=group,
                task="diagnostic",
                status="validation_complete",
                method=f"source audit {k} E{e}",
                dataset="QXS-SAROPT",
                split="val",
                offset=0,
                sample_count=160,
                split_manifest=custom.as_posix(),
                split_manifest_sha256=sha(custom),
                result_dir=scores.parent.as_posix(),
                raw_metrics=(scores.parent / (k + ".csv")).as_posix(),
                metadata_path=(output / "run_metadata.json").as_posix(),
                metrics=values,
                metric_profile="paper",
                output_policy="saved_rgb_uint8_then_y",
                metric_source=dict(
                    type="json_paths",
                    path=scores.as_posix(),
                    paths={h: [k, h] for h in values},
                ),
            )
            if k in exp.ARMS:
                entry.update(
                    checkpoint=model_path(k, e).as_posix(),
                    checkpoint_sha256=meta["checkpoint_hashes"][str(e)][k],
                )
            entries.append(entry)
    exp.d.register_many(entries)


def model_path(k, e):
    return exp.d.ckpt(exp.ROOT, k, e)


def run(m, spec, token, z, smoke, workers, device):
    full = spec["cohorts"][z]
    ids = ["11362"] if smoke else full
    if not set(ids) <= set(full):
        raise ValueError("Smoke scene must be from confirm")
    output = ROOT / token / (("smoke_" + uuid4().hex[:12]) if smoke else z)
    if not output.exists():
        work = p.stage_dir(output)
        for k in CONTROLS:
            (work / "controls" / k).mkdir(parents=True)
        archive = {(e, k): load_scores(e, z, k, full) for e in EPOCHS for k in exp.ARMS}
        data, files, counts = {}, [], []
        with ThreadPoolExecutor(max_workers=workers, initializer=p.init_worker) as pool:
            for i, result, info, regions in pool.map(
                lambda item: scene(work, m, z, item, archive, device), ids
            ):
                data[i] = result
                files.extend(info)
                counts.append(regions)
                if len(data) % 10 == 0:
                    print(z, len(data), "/", len(ids), flush=True)
        summarize(work, ids, data)
        rows(work / "image_hashes.csv", ("scene", "epoch", "method", "sha256"), files)
        rows(
            work / "sources.csv",
            ("scene", "opt_sha256", "sar_sha256", "valid_pixels", "flat_pixels"),
            counts,
        )
        custom = work / "selected_split_manifest.json"
        write(
            custom,
            dict(
                dataset="QXS-SAROPT",
                source_manifest_sha256=p.SPLIT_SHA,
                optical_dir=m["optical_dir"],
                sar_dir=m["sar_dir"],
                splits=dict(train=[], val=ids, test=[]),
            ),
        )
        write(
            work / "run_metadata.json",
            dict(
                protocol=spec,
                token=token,
                manifest_sha256=sha(custom),
                cohort=z,
                smoke=smoke,
                device=exp.d.device_identity(device),
                rgb_root=(exp.DEST / "direct_rgb").as_posix(),
                checkpoint_hashes={
                    str(e): read(exp.DEST / f"e{e}_{z}" / "run_metadata.json")[
                        "checkpoint_hashes"
                    ]
                    for e in EPOCHS
                },
            ),
        )
        work.rename(output)
    print("Results:", output.resolve(), flush=True)
    if not smoke:
        register(output, token, z)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "smoke", "dev", "confirm", "all"))
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    parser.add_argument("--metric-profile", choices=["paper"], default="paper")
    args = parser.parse_args()
    device = exp.d.cuda_device(args.device)
    m, spec, digest = plan()
    token = digest[:12]
    print("Ready", device, ROOT / token, flush=True)
    if args.mode == "preflight":
        return
    for z in (
        ["dev", "confirm"]
        if args.mode == "all"
        else ["confirm" if args.mode == "smoke" else args.mode]
    ):
        run(m, spec, token, z, args.mode == "smoke", args.workers, device)


if __name__ == "__main__":
    main()
