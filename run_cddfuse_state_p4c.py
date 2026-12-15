"""P4-C: select the correction using only sources and the original E16 output."""

import argparse
import hashlib
import json
from pathlib import Path, WindowsPath
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from uuid import uuid4
import run_cddfuse_balance_p4 as b
from run_cddfuse_conditional_p1 import read, write, rows, sha
import numpy as np
import torch

p, q, r, A = b.p, b.q, b.r, b.A
ROOT = Path("test_result/cddfuse_state_p4c_v1")
LOCK = "64a9a41190661abf473e37c3f7c0f86351954cd734510f8b9b89a1579584df1a"
P4 = b.ROOT / ("eval_" + LOCK[:12])
SEED = 20261221
N = 160
FIXED = [b.mix_id("S", w, u) for w in (50, 25, 75) for u in (1500, 3000)]
BANK = [A, *FIXED]
C1, C2 = FIXED[:2]
CONT = "C6_continuous"
FIELDS = (
    "intensity",
    "gradient",
    "over",
    "under",
    "overshoot_rate",
    "mismatch",
    "ratio",
)
REPEATS = 2000


def reserve(valid, excluded, prior, dev):
    pool = sorted(
        set(valid) - set(excluded) - set(prior) - set(dev) - {"4666"}, key=int
    )
    return sorted(
        np.random.default_rng(SEED).choice(pool, N, replace=False).tolist(), key=int
    )


def plan():
    m, selected, _ = b.prepare(False)
    meta = read(P4 / "run_metadata.json")
    protocol = read(P4 / "protocol.json")
    ids = [x["scene"] for x in selected]
    if (
        meta["protocol_sha256"] != LOCK
        or meta["mode"] != "val160"
        or meta["checkpoint_sha256"] != p.CKPT_SHA
        or meta["metric_profile"] != "paper"
        or meta["output_policy"] != "saved_rgb_uint8_then_y"
        or sha(P4 / "selected_split_manifest.json") != meta["selected_sha256"]
        or protocol["code"] != sha(b.__file__)
        or protocol["p3_code"] != sha(r.__file__)
        or protocol["dependencies"] != p.provenance()
        or ids != [x["scene"] for x in meta["selected"]]
    ):
        raise ValueError("P4 protocol mismatch")
    _, valid, excluded, _ = p.split_info()
    prior = read(p.P0)
    excluded.update(prior["exclusions"]["excluded_in_val"])
    held = reserve(valid, excluded, prior["candidate_scene_ids"], ids)
    paths = [
        "protocol.json",
        "run_metadata.json",
        "region_guards.csv",
        "dose.csv",
        *(k + "/" + f for k in BANK for f in ("metrics.csv", "diagnostics.csv")),
    ]
    spec = dict(
        parent=LOCK,
        code=sha(__file__),
        p4_code=sha(b.__file__),
        seed=SEED,
        dev=ids,
        confirm=held,
        checkpoint=p.CKPT_SHA,
        split_sha256=p.SPLIT_SHA,
        features=FIELDS,
        bank=BANK,
        p4_hashes={f: sha(P4 / f) for f in paths},
        repeats=REPEATS,
    )
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    return m, selected, spec, digest


def rules(x):
    ei, eg, over, under, _, _, ratio = x.T
    return {
        "C3_gradient": np.where(eg >= 0.06, 2, 1),
        "C4_ratio": np.where(ratio >= 1.0, 2, 1),
        "C5_excess": np.where((over >= 0.025) & (under >= 0.015), 2, 1),
        "C7_abstain": np.where(eg < 0.02, 0, np.where(ratio >= 1.0, 2, 1)),
    }


def continuous(eg):
    return 0.0015 + 0.0015 * float(np.clip((eg - 0.03) / 0.07, 0.0, 1.0))


def fit(x, y):
    mu = x.mean(0)
    scale = np.maximum(x.std(0), 1e-7)
    z = (x - mu) / scale
    w = np.linalg.solve(z.T @ z + 10 * np.eye(z.shape[1]), z.T @ (y - y.mean(0)))
    return dict(
        center=mu.tolist(),
        scale=scale.tolist(),
        weights=w.tolist(),
        bias=y.mean(0).tolist(),
    )


def apply_model(x, model):
    return (
        (x - np.asarray(model["center"])) / np.asarray(model["scale"])
    ) @ np.asarray(model["weights"]) + model["bias"]


def crossfit(x, y):
    fold = np.random.default_rng(SEED).permutation(len(x)) % 5
    out = np.empty_like(y, dtype=float)
    for f in range(5):
        test = fold == f
        out[test] = apply_model(x[test], fit(x[~test], y[~test]))
    return out, fold


def utility(values, passed, names):
    # Equal normalized gains for the four main metrics. No-op utility is zero.
    delta = values - values[:, 0:1]
    z = np.stack(
        [
            delta[:, :, names.index(k)] / scale
            for k, scale in [
                ("MI", 0.03),
                ("Qabf", 0.001),
                ("Nabf", -0.01),
                ("VIF", 0.0015),
            ]
        ],
        axis=2,
    )
    safe = passed & np.isfinite(z).all(2)
    for k, tol in [("FMI", 0.005), ("SCD", 0.01), ("SSIM", 0.001), ("MS_SSIM", 0.001)]:
        safe &= delta[:, :, names.index(k)] >= -tol
    score = np.where(safe, np.clip(z, -2, 2).mean(2), -2.0)
    score[:, 0] = 0
    return score


def archived(ids, names):
    data = {i: {} for i in ids}
    for k in BANK:

        def load(file, keys):
            raw = [x for x in q.table(P4 / k / file) if x["image"] in data]
            if [x["image"] for x in raw] != ids:
                raise ValueError("Archive row mismatch")
            return [tuple(float(x[h] or "nan") for h in keys) for x in raw]

        for i, v, w in zip(
            ids, load("metrics.csv", names), load("diagnostics.csv", p.EXTRA)
        ):
            data[i][k] = (v, w, ())
    guard = [x for x in q.table(P4 / "region_guards.csv") if x["case"] in FIXED]
    dose = {
        (x["scene"], x["case"]): float(x["saved_rms"])
        for x in q.table(P4 / "dose.csv")
        if x["case"] in FIXED
    }
    return data, guard, dose


def probe(models, losses, device, pair, scene, work, mode, check):
    import cv2
    from run_dcfd_frozen import source_pair, quantize
    from test_OS import forward_variant
    from diagnose_lwpd_e2_gate_causality import compose_rgb_y

    _, sar8, col, (opt, sar) = source_pair(pair, device)
    valid, masks, _, _ = p.evidence(col[:, :, 0], sar8)
    if not valid.any():
        raise ValueError("No valid support " + scene)
    zones = {
        k: torch.as_tensor(v, device=device)[None, None]
        for k, v in dict(valid=valid, **masks).items()
    }
    t = r.targets(opt, sar, losses, zones)
    with torch.no_grad():
        y = forward_variant(models, "original", opt, sar)[0]
    anchor, ref = compose_rgb_y(quantize(y), col)
    files = {}

    def save(k, bgr, out):
        path = work / k / "rgb" / f"{scene}.png"
        ok, encoded = cv2.imencode(".png", bgr)
        if not ok:
            raise ValueError("PNG encoding failed")
        p.atomic_rgb(path, encoded.tobytes())
        files[k] = (path, hashlib.sha256(out.tobytes()).hexdigest())

    if mode == "smoke":
        save(A, anchor, ref)
    else:
        path = (
            (q.P1 / A if mode == "dev" else p.ARCHIVE / "control_e16")
            / "rgb"
            / f"{scene}.png"
        )
        np.testing.assert_array_equal(
            cv2.imread(str(path)), anchor, err_msg="E16 drift " + scene
        )
        files[A] = (path, hashlib.sha256(ref.tobytes()).hexdigest())
    keep = t["valid"]
    diff = (losses.sobel(y) - t["tg"])[keep]
    ei = float((y - t["ti"])[keep].abs().mean())
    eg = float(diff.abs().mean())
    features = [
        ei,
        eg,
        float(diff.relu().mean()),
        float((-diff).relu().mean()),
        float((diff > 0).float().mean()),
        float(t["mismatch"][keep].float().mean()),
        eg / (ei + 1e-8),
    ]
    vec, _, _ = r.objective_vectors(y, t, losses, opt, sar)
    structure = vec["L4"] - vec["I"]
    target = continuous(eg)
    alias = C1 if target == 0.0015 else C2 if target == 0.003 else None
    tasks = {
        k: (b.ARMS[k][3], b.ARMS[k][2] * 1e-6) for k in FIXED if mode != "dev" or check
    }
    if not alias:
        tasks[CONT] = (50, target)
    doses = {A: 0.0}
    for k, (weight, goal) in tasks.items():
        direction = -b.unit(b.balanced(vec["I"], structure, weight))

        def render(step):
            bgr, out = compose_rgb_y(quantize((y + step * direction).clamp(0, 1)), col)
            return b.dose(out, ref)[0], (bgr, out)

        actual, _, (bgr, out), _, hit = r.calibrate(
            render, goal, 0.05, target=goal, trials=b.TRIALS
        )
        if not hit:
            raise ValueError(f"RMS mismatch {scene} {k}: {actual}/{goal}")
        if mode == "dev" and k in FIXED:
            np.testing.assert_array_equal(
                cv2.imread(str(P4 / k / "rgb" / f"{scene}.png")), bgr
            )
            continue
        save(k, bgr, out)
        doses[k] = actual
    return files, features, alias, doses


def infer(work, m, selected, mode, workers, names):
    from train_OS import seed_everything, OpticalSARLosses
    from test_OS import load_variant_models
    from run_dcfd_frozen import device_identity
    from run_e2_iccr_validation import cuda_device

    seed_everything(42)
    device = cuda_device("cuda")
    losses = OpticalSARLosses().to(device).eval().requires_grad_(False)
    with torch.serialization.safe_globals([WindowsPath]):
        models, actual = load_variant_models(p.CKPT, "cuda", requested="original")
    if actual != "original":
        raise ValueError(actual)
    for model in models.values():
        model.eval().requires_grad_(False)
    ids = [x["scene"] for x in selected]
    if mode == "dev":
        data, guards, doses = archived(ids, names)
    else:
        cache = p.archive(set(ids), names) if mode == "confirm" else {}
        data = {i: {A: cache[i]} if i in cache else {} for i in ids}
        guards, doses = [], {}
    for k in [*BANK, CONT]:
        (work / k).mkdir()
        if k == CONT or (mode != "dev" and (k != A or mode == "smoke")):
            (work / k / "rgb").mkdir()
    pending, features, aliases = {}, {}, {}

    def drain():
        for f in wait(pending, return_when=FIRST_COMPLETED).done:
            i = pending.pop(f)
            scores, regions, _ = f.result()
            data[i].update(scores)
            for k in regions:
                for sc, z, src, key, limit in p.GUARDS:
                    idx = p.REG.index(key) + 1
                    u, v = [regions[h][sc, z, src][idx] for h in (A, k)]
                    delta = None if u is None or v is None else v - u
                    guards.append(
                        dict(
                            scene=i,
                            case=k,
                            scale=sc,
                            zone=z,
                            source=src,
                            metric=key,
                            limit=limit,
                            delta=delta,
                            **{
                                "pass": str(
                                    bool(
                                        delta is not None
                                        and np.isfinite(delta)
                                        and delta >= -limit
                                    )
                                )
                            },
                        )
                    )

    with ThreadPoolExecutor(max_workers=workers, initializer=p.init_worker) as pool:
        for j, row in enumerate(selected):
            i = row["scene"]
            pair = p.image_pair(m, i)
            if [sha(f) for f in pair] != row["source_sha256"]:
                raise ValueError("Source drift " + i)
            files, features[i], aliases[i], ds = probe(
                models, losses, device, pair, i, work, mode, j == 0
            )
            doses.update({(i, k): v for k, v in ds.items()})
            pending[pool.submit(p.score_scene, pair, files, data[i].get(A))] = i
            if len(pending) >= 2 * workers:
                drain()
            if (j + 1) % 10 == 0:
                print(mode, j + 1, "/", len(ids), flush=True)
        while pending:
            drain()
    for i in ids:
        if aliases[i]:
            data[i][CONT] = data[i][aliases[i]]
            doses[i, CONT] = doses[i, aliases[i]]
    lookup = {
        (v["scene"], v["case"], v["scale"], v["zone"], v["source"], v["metric"]): v
        for v in guards
    }
    if len(lookup) != len(guards):
        raise ValueError("Duplicate guard records")

    def valid(i, k):
        k = (aliases[i] or CONT) if k == CONT else k
        items = [lookup[i, k, sc, z, src, key] for sc, z, src, key, _ in p.GUARDS]
        return all(
            v["pass"] == "True"
            and v["delta"] not in (None, "")
            and np.isfinite(float(v["delta"]))
            for v in items
        )

    passed = np.array([[valid(i, k) for k in [*BANK, CONT]] for i in ids])
    columns = (
        "scene",
        "case",
        "scale",
        "zone",
        "source",
        "metric",
        "limit",
        "delta",
        "pass",
    )
    rows(work / "region_guards.csv", columns, ([v[h] for h in columns] for v in guards))
    rows(
        work / "state.csv",
        ("scene", *FIELDS, "continuous_target", "continuous_alias"),
        ((i, *features[i], continuous(features[i][1]), aliases[i]) for i in ids),
    )
    return (
        data,
        passed,
        doses,
        np.array([features[i] for i in ids]),
        device_identity(device),
    )


def permutations(work, policies, values, common, bands, names):
    rng = np.random.default_rng(SEED + 1)
    records = []
    for label in ("C4_ratio", "C7_abstain", "C10_predict"):
        route = policies[label]
        for scheme, blocks in [
            ("global", np.zeros(len(bands))),
            ("within_band", bands),
        ]:
            draws = np.stack([q.shuffled(route, blocks, rng) for _ in range(REPEATS)])
            for j, key in enumerate(names):
                ix = np.flatnonzero(common[:, j])
                if not len(ix):
                    continue
                base = values[ix, 0, j]
                actual = (values[ix, route[ix], j] - base).mean()
                null = (values[ix, draws[:, ix], j] - base).mean(1)
                sign = -1 if key == "Nabf" else 1
                tail = (1 + (sign * null >= sign * actual - 1e-12).sum()) / (
                    1 + REPEATS
                )
                records.append(
                    (
                        label,
                        scheme,
                        key,
                        len(ix),
                        actual,
                        null.mean(),
                        actual - null.mean(),
                        tail,
                        np.mean(draws != route),
                    )
                )
    rows(
        work / "permutations.csv",
        (
            "policy",
            "scheme",
            "metric",
            "n",
            "actual_delta",
            "null_mean_delta",
            "actual_minus_null",
            "one_sided_p",
            "changed_fraction",
        ),
        records,
    )


def analyze(work, selected, mode, model, data, passed, doses, x, names):
    from run_e2_aspr_pilot import summarize

    ids = [v["scene"] for v in selected]
    bands = np.array([v["band"] for v in selected])
    pos = np.arange(len(ids))
    bank = [*BANK, CONT]
    values = np.array([[data[i][k][0] for k in bank] for i in ids], float)
    common = np.isfinite(values).all(1)
    policies = rules(x)
    rng = np.random.default_rng(SEED)
    policies["C8_shuffle"] = q.shuffled(policies["C7_abstain"], np.zeros(len(ids)), rng)
    policies["C9_band_shuffle"] = q.shuffled(policies["C7_abstain"], bands, rng)
    if mode != "smoke":
        if mode == "confirm":
            pred = apply_model(x, model)
            fold = np.full(len(ids), -1)
        scores = utility(values[:, : len(BANK)], passed[:, : len(BANK)], names)
        if mode == "dev":
            pred, fold = crossfit(x, scores)
            write(work / "frozen_model.json", fit(x, scores))
        policies["C10_predict"] = pred.argmax(1)
        policies["oracle_diagnostic"] = scores.argmax(1)
        rows(
            work / "predictions.csv",
            ("scene", "fold", *BANK),
            ((i, f, *v) for i, f, v in zip(ids, fold, pred)),
        )
        permutations(work, policies, values, common, bands, names)
    routes = {k: np.full(len(ids), j) for j, k in enumerate(bank)}
    routes.update(policies)
    outputs = {}
    for k, route in routes.items():
        (work / k).mkdir(exist_ok=True)
        outputs[k] = [data[i][bank[j]] for i, j in zip(ids, route)]
    pairs = [(ref, k) for ref in (A, C1, C2) for k in routes if ref != k]
    pairs.extend((FIXED[4], k) for k in [*policies, CONT])
    pairs += [(k, "C7_abstain") for k in ("C4_ratio", "C8_shuffle", "C9_band_shuffle")]
    if mode != "smoke":
        pairs.extend([(k, "C10_predict") for k in ("C4_ratio", "C7_abstain", CONT)])
    means = summarize(
        work, ids, outputs, pairs, diagnostic_fields=(), source_metrics=p.EXTRA
    )
    write(work / "registry_metrics.json", means)
    rows(
        work / "selection_counts.csv",
        ("policy", "action", "count"),
        (
            (label, bank[j], int((route == j).sum()))
            for label, route in policies.items()
            for j in range(len(BANK))
        ),
    )
    rows(
        work / "routes.csv",
        ("scene", "policy", "action", "rms", "guard_pass"),
        (
            (i, k, bank[j], doses[i, bank[j]], passed[n, j])
            for k, route in routes.items()
            for n, (i, j) in enumerate(zip(ids, route))
        ),
    )
    summary = []
    core = [names.index(k) for k in ("MI", "Qabf", "Nabf", "VIF")]
    for k, route in routes.items():
        delta = values[pos, route] - values[:, 0]
        safe = passed[pos, route]
        for band in ["all", *np.unique(bands)]:
            mask = np.ones(len(ids), bool) if band == "all" else bands == band
            joint = common[:, core].all(1) & (delta[:, core] * [1, 1, -1, 1] > 0).all(1)
            summary.append(
                (
                    band,
                    k,
                    mask.sum(),
                    (mask & (route == 0)).sum(),
                    (mask & ~safe).sum(),
                    (mask & joint & safe).sum(),
                    np.mean(
                        [
                            doses[i, bank[j]]
                            for i, j, use in zip(ids, route, mask)
                            if use
                        ]
                    ),
                    *(
                        (
                            delta[mask & common[:, j], j].mean()
                            if (mask & common[:, j]).any()
                            else None
                        )
                        for j in range(len(names))
                    ),
                )
            )
    rows(
        work / "overview.csv",
        (
            "band",
            "policy",
            "n",
            "unchanged",
            "guard_fail_or_missing",
            "joint_wins_safe",
            "mean_rms",
            *("delta_" + k for k in names),
        ),
        summary,
    )


def register(output, digest, mode):
    from run_e2_matched_no_pac import register_many

    meta = p.read(output / "run_metadata.json")
    custom = output / "selected_split_manifest.json"
    if (
        meta["protocol_sha256"] != digest
        or p.sha(custom) != meta["selected_sha256"]
        or meta["mode"] != mode
    ):
        raise ValueError("Wrong run identity")
    group = f"QXS-CDDFUSE-P4C-{mode.upper()}-{digest[:12]}"
    means = p.read(output / "registry_metrics.json")
    entries = []
    for k, scores in means.items():
        entries.append(
            dict(
                id=f"{group}-{k}",
                comparable_group=group,
                method=f"P4C {mode} {k}",
                task="diagnostic",
                status="validation_complete",
                dataset="QXS-SAROPT",
                split="val",
                offset=0,
                sample_count=len(meta["selected"]),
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


def run(mode, root, m, dev, spec, digest, workers):
    from run_e2_aspr_pilot import METRICS

    output = root / (mode if mode != "smoke" else "smoke_" + uuid4().hex[:12])
    if output.exists():
        register(output, digest, mode)
        print("Existing results:", output)
        return
    model = None
    model_hash = None
    if mode == "confirm":
        parent = root / "dev"
        meta = read(parent / "run_metadata.json")
        model_hash = sha(parent / "frozen_model.json")
        if (
            meta["mode"] != "dev"
            or meta["protocol_sha256"] != digest
            or model_hash != meta["model_sha256"]
        ):
            raise ValueError("Development model mismatch")
        model = read(parent / "frozen_model.json")
    if mode == "dev":
        selected = dev
    else:
        ids = ["4666"] if mode == "smoke" else spec["confirm"]
        selected = [
            dict(
                scene=i,
                band="lt12000" if int(i) < 12000 else "ge12000",
                source_sha256=[sha(f) for f in p.image_pair(m, i)],
            )
            for i in ids
        ]
    work = p.stage_dir(output)
    custom = work / "selected_split_manifest.json"
    write(
        custom,
        dict(
            dataset="QXS-SAROPT",
            optical_dir=m["optical_dir"],
            sar_dir=m["sar_dir"],
            source_manifest=p.MANIFEST.as_posix(),
            source_manifest_sha256=p.SPLIT_SHA,
            splits=dict(train=[], val=[v["scene"] for v in selected], test=[]),
        ),
    )
    data, passed, doses, x, device = infer(work, m, selected, mode, workers, METRICS)
    analyze(work, selected, mode, model, data, passed, doses, x, list(METRICS))
    write(
        work / "run_metadata.json",
        dict(
            mode=mode,
            protocol_sha256=digest,
            checkpoint=p.CKPT.as_posix(),
            checkpoint_sha256=p.CKPT_SHA,
            split="val",
            selected=selected,
            selected_sha256=sha(custom),
            metric_profile="paper",
            output_policy="saved_rgb_uint8_then_y",
            device=device,
            model_sha256=(
                sha(work / "frozen_model.json") if mode == "dev" else model_hash
            ),
            archive=P4.as_posix() if mode == "dev" else p.ARCHIVE.as_posix(),
            common_finite_counts={
                k: len(selected) - len(v)
                for k, v in read(work / "excluded_scene_ids.json").items()
            },
        ),
    )
    work.rename(output)
    print("Results:", output, flush=True)
    if mode != "smoke":
        register(output, digest, mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=["preflight", "plan", "dev", "confirm", "all", "smoke"]
    )
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    parser.add_argument("--metric-profile", choices=["paper"], default="paper")
    parser.add_argument("--workers", choices=range(1, 7), type=int, default=4)
    args = parser.parse_args()
    m, dev, spec, digest = plan()
    from run_e2_iccr_validation import cuda_device

    if sha(p.CKPT) != p.CKPT_SHA:
        raise ValueError("Wrong checkpoint")
    root = ROOT / digest[:12]
    print("Ready", cuda_device("cuda"), root, flush=True)
    if args.mode == "preflight":
        return
    if args.mode != "smoke":
        root.mkdir(parents=True, exist_ok=True)
        lock = root / "protocol.json"
        if not lock.exists():
            temp = root / (uuid4().hex + ".tmp")
            write(temp, spec)
            temp.rename(lock)
        if json.dumps(read(lock), sort_keys=True) != json.dumps(spec, sort_keys=True):
            raise ValueError("Locked plan differs")
    if args.mode == "plan":
        return
    if args.mode == "confirm" and not (root / "dev").exists():
        raise ValueError("Run dev first to freeze the predictor")
    for phase in ["dev", "confirm"] if args.mode == "all" else [args.mode]:
        run(phase, root, m, dev, spec, digest, args.workers)


if __name__ == "__main__":
    main()
