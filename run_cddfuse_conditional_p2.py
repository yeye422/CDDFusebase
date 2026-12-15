"""P2 frozen dose response, guarded oracle and source-only routing diagnostics."""

import argparse
import csv
import hashlib
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path, WindowsPath
from uuid import uuid4

import run_cddfuse_conditional_p1 as p
import numpy as np

ROOT = Path("test_result/cddfuse_conditional_p2_v1")
LOCK = "e602d1f672a833bd4225a885a9dd250c7fbe1e855af25096cfb04ccb3d96516a"
P1 = p.ROOT / ("eval_" + LOCK[:12])
A, B, C, D, E, F, G, H = p.CASES
SEED = 20261217
REPEATS = 2000
LIMITS = dict(
    MI=0.01, FMI=0.005, Qabf=0.0005, VIF=0.0005, SCD=0.01, SSIM=0.001, MS_SSIM=0.001
)
RAD = (
    "sar10",
    "sar50",
    "sar90",
    "sar_cv",
    "bright_fraction",
    "opt_contrast",
    "sar_contrast",
    "valid_frac",
)
GEO = (
    "coarse_disagreement",
    "coarse_alignment",
    "sar_fine_texture",
    "coarse_both_frac",
    "energy_ratio",
    "scale_ratio",
)


def table(path):
    with path.open(encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def grid(b, d):
    return {
        A: [0.0, 0.0],
        B: [b, 0.0],
        C: [0.0, d],
        D: [b, d],
        "b15": [0.015, 0.0],
        "b24": [0.024, 0.0],
        "b30": [0.03, 0.0],
        "d64": [0.0, 0.064],
        "d96": [0.0, 0.096],
        "d120": [0.0, 0.12],
        "b15_d64": [0.015, 0.064],
        "b24_d96": [0.024, 0.096],
        "b24_dlow": [0.024, d],
        "blow_d96": [b, 0.096],
    }


def prepare(smoke):
    if p.sha(p.PLAN / "plan.json") != LOCK or p.sha(p.MANIFEST) != p.SPLIT_SHA:
        raise ValueError("P1 plan or parent manifest changed")
    plan = p.read(p.PLAN / "plan.json")
    meta = p.read(P1 / "run_metadata.json")
    if (
        meta["plan_sha256"] != LOCK
        or meta["selected"] != plan["selected"]
        or meta["checkpoint_sha256"] != p.CKPT_SHA
        or meta["split"] != "val"
        or meta["metric_profile"] != "paper"
        or meta["output_policy"] != "saved_rgb_uint8_then_y"
        or plan["code"] != p.provenance()
    ):
        raise ValueError("P1 provenance mismatch")
    m = p.read(p.MANIFEST)
    selected = plan["selected"]
    ids = [r["scene"] for r in selected]
    if (
        len(set(ids)) != p.N
        or len(ids) != p.N
        or not set(ids) <= set(map(str, m["splits"]["val"]))
    ):
        raise ValueError("Unexpected cohort")
    b, d = selected[0]["arms"][D]
    doses = grid(b, d)
    if any(r["arms"][k] != v for r in selected for k, v in list(doses.items())[:4]):
        raise ValueError("P1 fixed gains changed")
    if smoke:
        selected = [
            dict(scene="4666", band="smoke", stratum="smoke", adaptive=[0.012, 0.048])
        ]
    for r in selected:
        band = [x["adaptive"] for x in selected if x["band"] == r["band"]]
        r["band_mean"] = np.mean(band, axis=0).tolist()
    return m, selected, doses


def features(pair):
    import cv2

    o, s = p.sources(*pair)
    valid, _, refs, stats = p.evidence(o, s)
    if not stats:
        raise ValueError("Insufficient valid pixels for the source probe")
    sar = s.astype(float) / 255.0
    mean = cv2.blur(sar, (7, 7))
    sd = np.sqrt(np.maximum(cv2.blur(sar**2, (7, 7)) - mean**2, 0.0))
    lo, mid, hi = np.quantile(sar[valid], [0.1, 0.5, 0.9])
    energy = lambda scale, j: np.mean(refs[scale][j][2][valid] ** 2)
    stats.update(
        sar10=lo,
        sar50=mid,
        sar90=hi,
        sar_cv=np.median((sd / np.maximum(mean, 0.05))[valid]),
        bright_fraction=np.mean(sar[valid] > 0.9),
        energy_ratio=energy("fine", 1) / (energy("fine", 0) + 1e-8),
        scale_ratio=energy("fine", 1) / (energy("coarse", 1) + 1e-8),
    )
    return [float(stats[k]) for k in RAD + GEO]


def archived(ids, names):
    # P1 metrics.csv contains raw observations followed by mean and std.
    data = {i: {} for i in ids}
    region = {i: {k: {} for k in p.CASES} for i in ids}
    for k in p.CASES:

        def load(file, fields):
            raw = [r for r in table(P1 / k / file) if r["image"] in data]
            if [r["image"] for r in raw] != ids:
                raise ValueError(f"Wrong P1 row order or count for {k}")
            return [tuple(float(r[j] or "nan") for j in fields) for r in raw]

        for i, v, t in zip(
            ids, load("metrics.csv", names), load("diagnostics.csv", p.EXTRA)
        ):
            data[i][k] = (v, t, ())
    for r in table(P1 / "regional_scene.csv"):
        key = (r["scale"], r["zone"], r["reference"])
        region[r["scene"]][r["case"]][key] = (
            int(r["valid_pixels"]),
            *(float(r[j]) if r[j] else None for j in p.REG),
        )
    return data, region


def infer(work, m, selected, doses, workers, smoke, names):
    import torch, cv2
    from run_dcfd_frozen import source_pair, quantize, device_identity
    from train_OS import seed_everything
    from test_OS import load_variant_models
    from run_e2_iccr_validation import cuda_device
    from diagnose_lwpd_e2_gate_causality import compose_rgb_y

    if p.sha(p.CKPT) != p.CKPT_SHA:
        raise ValueError("E16 hash mismatch")
    seed_everything(42)
    device = cuda_device("cuda")
    with torch.serialization.safe_globals([WindowsPath]):
        models, actual = load_variant_models(p.CKPT, "cuda", requested="original")
    if actual != "original":
        raise ValueError(actual)
    for model in models.values():
        model.eval().requires_grad_(False)
    ids = [r["scene"] for r in selected]
    if smoke:
        data, reg = {ids[0]: {}}, {ids[0]: {}}
    else:
        data, reg = archived(ids, names)
    pending = {}

    def drain():
        for future in wait(pending, return_when=FIRST_COMPLETED).done:
            i = pending.pop(future)
            scores, regions, _ = future.result()
            data[i].update(scores)
            reg[i].update(regions)
            print("Scored", i, flush=True)

    with ThreadPoolExecutor(max_workers=workers, initializer=p.init_worker) as pool:
        for ix, r in enumerate(selected):
            i = r["scene"]
            pair = p.image_pair(m, i)
            if not smoke and [p.sha(f) for f in pair] != r["source_sha256"]:
                raise ValueError(f"Changed source {i}")
            r["features"] = features(pair)
            _, _, col, (opt, sar) = source_pair(pair, device)
            arms = {k: v for k, v in doses.items() if smoke or k not in data[i]}
            arms["band_mean"] = r["band_mean"]
            files = {}
            if not smoke:
                anchor = P1 / A / "rgb" / f"{i}.png"
                files[A] = (anchor, None)
                if ix == 0:
                    arms[A] = [0.0, 0.0]
            for k, f in p.predictions(models, opt, sar, arms, ix == 0):
                bgr, y = compose_rgb_y(quantize(f), col)
                if k == A and not smoke:
                    np.testing.assert_array_equal(cv2.imread(str(anchor)), bgr)
                    continue
                path = work / k / "rgb" / f"{i}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                ok, encoded = cv2.imencode(".png", bgr)
                if not ok:
                    raise ValueError("PNG encoding failed")
                p.atomic_rgb(path, encoded.tobytes())
                files[k] = (path, hashlib.sha256(y.tobytes()).hexdigest())
            if not smoke:
                from rescore_qxs_test1000_rgb_paper import rgb_y

                files[A] = (anchor, hashlib.sha256(rgb_y(anchor).tobytes()).hexdigest())
            pending[pool.submit(p.score_scene, pair, files, data[i].get(A))] = i
            if len(pending) >= workers * 2:
                drain()
        while pending:
            drain()
    return data, reg, device_identity(device)


def safe_choices(x, names, guarded):
    """One constrained oracle and separate metric ceilings. A is the no-op."""
    delta = x - x[:, 0:1, :]
    finite = np.isfinite(x).all(2)
    valid = guarded & finite
    for key, tol in LIMITS.items():
        valid &= delta[:, :, names.index(key)] >= -tol
    valid[:, 0] = True
    score = np.where(valid, -delta[:, :, names.index("Nabf")], -np.inf)
    score[:, 0] = 0
    choices = {"oracle_guarded": score.argmax(1)}
    for key in ("MI", "FMI", "Qabf", "VIF", "Nabf"):
        j = names.index(key)
        delta_j = delta[:, :, j] * (-1 if key == "Nabf" else 1)
        eligible = guarded & np.isfinite(delta_j)
        rank = np.where(eligible, delta_j, -np.inf)
        rank[:, 0] = 0
        choices["ceiling_" + key] = rank.argmax(1)
    return choices


def oof(x, y, fold):
    # Fixed ridge penalty. All standardization and coefficients use other folds only.
    out = np.empty(len(y))
    for f in np.unique(fold):
        test = fold == f
        train = ~test
        center = x[train].mean(0)
        z = (x - center) / np.maximum(x[train].std(0), 1e-8)
        mu = y[train].mean()
        w = np.linalg.solve(
            z[train].T @ z[train] + 10 * np.eye(x.shape[1]),
            z[train].T @ (y[train] - mu),
        )
        out[test] = mu + z[test] @ w
    return out


def shuffled(route, bands, rng):
    idx = np.arange(len(route))
    for b in np.unique(bands):
        mask = bands == b
        idx[mask] = rng.permutation(idx[mask])
    return route[idx]


def permutation_report(work, x, route, bands, common, names):
    rng = np.random.default_rng(SEED)
    pos = np.arange(len(route))
    summary = []
    for label, blocks in [("global", np.zeros(len(route))), ("within_band", bands)]:
        draws = np.stack([shuffled(route, blocks, rng) for _ in range(REPEATS)])
        np.save(work / f"{label}_routes.npy", draws.astype(np.uint8))
        for j, key in enumerate(names):
            use = pos[common[:, j]]
            if not len(use):
                continue
            baseline = x[use, 0, j]
            observed = (x[use, route[use], j] - baseline).mean()
            dist = (x[use, draws[:, use], j] - baseline).mean(1)
            sign = -1 if key == "Nabf" else 1
            tail = (1 + np.sum(sign * dist >= sign * observed - 1e-12)) / (REPEATS + 1)
            summary.append(
                (
                    label,
                    key,
                    len(use),
                    observed,
                    dist.mean(),
                    *np.quantile(dist, [0.025, 0.975]),
                    observed - dist.mean(),
                    tail,
                    np.mean(draws != route),
                )
            )
    p.rows(
        work / "permutations.csv",
        (
            "scheme",
            "metric",
            "n",
            "grid_minus_A",
            "shuffle_mean_delta",
            "shuffle_p025",
            "shuffle_p975",
            "grid_minus_shuffle",
            "one_sided_p",
            "changed_fraction",
        ),
        summary,
    )


def guards(work, ids, cases, region):
    passed = np.ones((len(ids), len(cases)), bool)
    records = []
    for i, scene in enumerate(ids):
        for j, k in enumerate(cases):
            for sc, z, ref, key, limit in p.GUARDS:
                v, w = (
                    region[scene][arm][sc, z, ref][1 + p.REG.index(key)]
                    for arm in (A, k)
                )
                val = w - v if v is not None and w is not None else None
                ok = val is not None and np.isfinite(val) and val >= -limit
                passed[i, j] &= ok
                records.append((scene, k, sc, z, ref, key, limit, val, ok))
    p.rows(
        work / "region_guards.csv",
        (
            "scene",
            "case",
            "scale",
            "zone",
            "source",
            "metric",
            "limit",
            "delta",
            "pass",
        ),
        records,
    )
    return passed


def analyze(work, selected, doses, data, reg, smoke):
    from run_e2_aspr_pilot import summarize, METRICS

    ids = [r["scene"] for r in selected]
    bands = np.array([r["band"] for r in selected])
    pos = np.arange(len(ids))
    grid_keys = list(doses)
    cases = grid_keys + ["band_mean"] + ([] if smoke else [E, F, G, H])
    for k in cases:
        (work / k).mkdir(exist_ok=True)
    outputs = {k: [data[i][k] for i in ids] for k in cases}
    passed = guards(work, ids, cases, reg)
    x = np.array([[data[i][k][0] for k in cases] for i in ids], float)
    common = np.isfinite(x).all(1)
    size = len(doses)
    choices = safe_choices(x[:, :size], METRICS, passed[:, :size])
    # Interaction = combined change less the two individual changes.
    interactions = []
    for joint, (b, d) in doses.items():
        if not (b and d):
            continue
        ib = list(doses.values()).index([b, 0.0])
        ic = list(doses.values()).index([0.0, d])
        residual = x[:, cases.index(joint)] - x[:, ib] - x[:, ic] + x[:, 0]
        for j, key in enumerate(METRICS):
            v = residual[common[:, j], j]
            interactions.append(
                (
                    joint,
                    key,
                    len(v),
                    v.mean() if len(v) else None,
                    np.median(v) if len(v) else None,
                )
            )
    p.rows(
        work / "interaction.csv",
        ("joint", "metric", "n", "mean_interaction", "median_interaction"),
        interactions,
    )
    # Quantize P1 gains in units of the corresponding P0 maximum.
    distance = (
        np.array([r["adaptive"] for r in selected])[:, None, :]
        - np.array(list(doses.values()))
    ) / [0.024, 0.096]
    route = np.sum(distance**2, axis=2).argmin(1)
    choices["grid_G"] = route
    features = np.array([r["features"] for r in selected])
    p.rows(
        work / "source_features.csv",
        ("scene", "band", "stratum", *RAD, *GEO),
        ((r["scene"], r["band"], r["stratum"], *r["features"]) for r in selected),
    )
    if not smoke:
        permutation_report(work, x, route, bands, common, METRICS)
        fold = np.random.default_rng(SEED).permutation(len(ids)) % 5
        target = x[:, 2, METRICS.index("Nabf")] - x[:, 1, METRICS.index("Nabf")]
        if not np.isfinite(target).all():
            raise ValueError("B/C Nabf missing")
        preds = {}
        for label, z in [
            ("radiometry", features[:, : len(RAD)]),
            ("structure", features[:, len(RAD) :]),
            ("both", features),
        ]:
            preds[label] = oof(z, target, fold)
            choices["oof_" + label] = np.where(preds[label] >= 0, 1, 2)
        # Retrospective band-only comparator. Never included in the source regressors.
        preds["band_only"] = np.array(
            [target[(fold != fold[i]) & (bands == bands[i])].mean() for i in pos]
        )
        if not np.isfinite(np.stack(list(preds.values()))).all():
            raise ValueError("Invalid out-of-fold prediction")
        choices["oof_band_only"] = np.where(preds["band_only"] >= 0, 1, 2)
        p.rows(
            work / "oof_predictions.csv",
            ("scene", "fold", "C_minus_B_Nabf", *preds),
            zip(ids, fold, target, *preds.values()),
        )
    for key, idx in choices.items():
        (work / key).mkdir()
        outputs[key] = [data[i][grid_keys[j]] for i, j in zip(ids, idx)]
    p.rows(
        work / "choices.csv",
        (
            "scene",
            "strategy",
            "selected_case",
            "base_drop",
            "detail_drop",
            "guard_pass",
        ),
        (
            (ids[i], label, grid_keys[j], *doses[grid_keys[j]], passed[i, j])
            for label, idx in choices.items()
            for i, j in enumerate(idx)
        ),
    )
    pairs = [(A, k) for k in outputs if k != A]
    pairs.extend((D, k) for k in outputs if k not in (A, D))
    if not smoke:
        pairs.extend((G, k) for k in ("grid_G", "band_mean", "oracle_guarded", H))
        pairs.extend((b, k) for b in (B, C) for k in choices if k.startswith("oof_"))
        pairs.extend(
            ("oof_band_only", k)
            for k in choices
            if k.startswith("oof_") and k != "oof_band_only"
        )
    means = summarize(
        work, ids, outputs, pairs, diagnostic_fields=(), source_metrics=p.EXTRA
    )
    p.write(work / "registry_metrics.json", means)
    report = []
    facets = [
        ("all", r["band"], r["stratum"], r["band"] + "/" + r["stratum"])
        for r in selected
    ]
    for label in dict.fromkeys(name for row in facets for name in row):
        mask = np.array([label in row for row in facets])
        for k in outputs:
            ix = choices[k] if k in choices else np.full(len(ids), cases.index(k))
            for j, name in enumerate(METRICS):
                use = mask & common[:, j]
                delta = x[pos, ix, j][use] - x[use, 0, j]
                sign = -1 if name == "Nabf" else 1
                report.append(
                    (
                        label,
                        k,
                        name,
                        mask.sum(),
                        use.sum(),
                        np.sum(mask & ~passed[pos, ix]),
                        delta.mean() if len(delta) else None,
                        int((sign * delta > 0).sum()),
                        int((sign * delta < 0).sum()),
                    )
                )
    p.rows(
        work / "dose_response.csv",
        (
            "group",
            "case",
            "metric",
            "total",
            "common",
            "guard_fail_or_missing",
            "mean_delta",
            "wins",
            "losses",
        ),
        report,
    )
    return means


def register(output, digest):
    from run_e2_matched_no_pac import register_many

    meta = p.read(output / "run_metadata.json")
    custom = output / "selected_split_manifest.json"
    if (
        meta["protocol_sha256"] != digest
        or p.sha(custom) != meta["selected_sha256"]
        or meta["mode"] != "val160"
    ):
        raise ValueError("Wrong run identity")
    group = "QXS-CDDFUSE-P2-FROZEN-" + digest[:12]
    means = p.read(output / "registry_metrics.json")
    entries = []
    for k, scores in means.items():
        entries.append(
            dict(
                id=f"{group}-{k}",
                comparable_group=group,
                method="P2 diagnostic " + k,
                task="diagnostic",
                status="validation_complete",
                dataset="QXS-SAROPT",
                split="val",
                offset=0,
                sample_count=p.N,
                split_manifest=custom.as_posix(),
                split_manifest_sha256=p.sha(custom),
                checkpoint=p.CKPT.as_posix(),
                checkpoint_sha256=p.CKPT_SHA,
                result_dir=(output / k).as_posix(),
                raw_metrics=(output / k / "metrics.csv").as_posix(),
                metadata_path=(output / "run_metadata.json").as_posix(),
                metrics=scores,
                metric_profile="paper",
                output_policy="saved_rgb_uint8_then_y",
                metric_source=dict(
                    type="json_paths",
                    path=(output / "registry_metrics.json").as_posix(),
                    paths={j: [k, j] for j in scores},
                ),
            )
        )
    register_many(entries)


def main():
    from run_e2_aspr_pilot import METRICS
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["all", "smoke", "register", "preflight"])
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    parser.add_argument("--metric-profile", choices=["paper"], default="paper")
    args = parser.parse_args()
    smoke = args.mode == "smoke"
    m, selected, doses = prepare(smoke)
    protocol = dict(
        code=p.sha(__file__),
        dependencies=p.provenance(),
        plan_sha256=LOCK,
        checkpoint_sha256=p.CKPT_SHA,
        doses=doses,
        limits=LIMITS,
        seed=SEED,
        repeats=REPEATS,
        grid_order=list(doses),
        p1_archive=P1.as_posix(),
    )
    digest = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    output = ROOT / (("smoke_" + uuid4().hex[:12]) if smoke else "eval_" + digest[:12])
    if args.mode == "register":
        register(output, digest)
        return
    if args.mode == "preflight":
        from run_e2_iccr_validation import cuda_device

        if p.sha(p.CKPT) != p.CKPT_SHA:
            raise ValueError("Wrong E16")
        print("Ready", cuda_device("cuda"), "scenes", len(selected), "output", output)
        return
    work = p.stage_dir(output)
    ids = [r["scene"] for r in selected]
    custom = work / "selected_split_manifest.json"
    p.write(
        custom,
        dict(
            dataset="QXS-SAROPT",
            optical_dir=m["optical_dir"],
            sar_dir=m["sar_dir"],
            source_manifest=p.MANIFEST.as_posix(),
            source_manifest_sha256=p.SPLIT_SHA,
            splits=dict(train=[], val=ids, test=[]),
        ),
    )
    p.write(work / "protocol.json", protocol)
    data, reg, device = infer(work, m, selected, doses, args.workers, smoke, METRICS)
    analyze(work, selected, doses, data, reg, smoke)
    excluded = p.read(work / "excluded_scene_ids.json")
    p.write(
        work / "run_metadata.json",
        dict(
            mode="smoke" if smoke else "val160",
            protocol_sha256=digest,
            checkpoint=p.CKPT.as_posix(),
            checkpoint_sha256=p.CKPT_SHA,
            split="val",
            selected_sha256=p.sha(custom),
            selected=selected,
            device=device,
            metric_profile="paper",
            output_policy="saved_rgb_uint8_then_y",
            guards=p.GUARDS,
            common_finite_counts={k: len(ids) - len(v) for k, v in excluded.items()},
            p1_hashes=(
                {}
                if smoke
                else {
                    str(f): p.sha(f)
                    for f in [
                        P1 / "regional_scene.csv",
                        P1 / "run_metadata.json",
                        *(
                            P1 / k / file
                            for k in p.CASES
                            for file in ("metrics.csv", "diagnostics.csv")
                        ),
                    ]
                }
            ),
            note="Oracle, ceiling and band mean are retrospective diagnostics, never deployment results.",
        ),
    )
    work.rename(output)
    print("Results:", output, flush=True)
    if not smoke:
        register(output, digest)


if __name__ == "__main__":
    main()
