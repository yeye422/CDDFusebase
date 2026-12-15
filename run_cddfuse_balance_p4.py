"""P4-A step response and P4-B normalized objective gradients on frozen E16."""

import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import hashlib
import json
from pathlib import Path, WindowsPath
from uuid import uuid4

import run_cddfuse_reach_p3 as r
from run_cddfuse_conditional_p1 import sha, read, rows, write
import numpy as np
import torch

p, q, A = r.p, r.q, r.A
ROOT = Path("test_result/cddfuse_balance_p4_v1")
PARENT = "e283e8c0988e93a699fb4e88a562f4ea42071d6c0fe4ab1ce49144acf973da21"
P3 = r.ROOT / ("eval_" + PARENT[:12])
STEPS = (750, 1500, 3000, 6000)
BALANCE_STEPS = (1500, 3000)
RATIOS = (0, 10, 25, 50, 75, 90, 100)
SCAN = (("I", 6), ("G", 6), ("L0", 6), ("L4", 6), ("L4", 4), ("L4", 0))


def name(obj, j, u):
    return f"{obj}_{r.SITES[j]}_u{u}"


def mix_id(kind, weight, u):
    if weight == 0:
        return name("I", 6, u)
    if weight == 100 and kind == "G":
        return name("G", 6, u)
    return name(f"{kind}{weight:03d}", 6, u)


ARMS = {name(obj, j, u): (obj, j, u, None) for obj, j in SCAN for u in STEPS}
for u in BALANCE_STEPS:
    for kind in ("G", "S"):
        for weight in RATIOS:
            ARMS.setdefault(mix_id(kind, weight, u), (kind, 6, u, weight))
CASES = [A, *ARMS]
REUSE = {name(obj, j, 3000): obj + "_" + r.SITES[j] for obj, j in SCAN}
TRIALS = 12


def prepare(smoke):
    m, selected, _, _ = r.prev.prepare(smoke)
    meta = read(P3 / "run_metadata.json")
    spec = read(P3 / "protocol.json")
    if (
        meta["protocol_sha256"] != PARENT
        or meta["mode"] != "val160"
        or meta["checkpoint_sha256"] != p.CKPT_SHA
        or meta["metric_profile"] != "paper"
        or meta["output_policy"] != "saved_rgb_uint8_then_y"
        or sha(P3 / "selected_split_manifest.json") != meta["selected_sha256"]
        or spec["code"] != sha(r.__file__)
        or spec["dependencies"] != p.provenance()
        or spec["target"] != 0.003
        or spec["relative_tolerance"] != r.TOL
        or spec["plan"] != q.LOCK
    ):
        raise ValueError("P3 provenance changed")
    if not smoke and [x["scene"] for x in selected] != [
        x["scene"] for x in meta["selected"]
    ]:
        raise ValueError("P3 cohort changed")
    files = [
        "protocol.json",
        "run_metadata.json",
        "reach.csv",
        "regional_scene.csv",
        *(
            k + "/" + f
            for k in [A, *REUSE.values()]
            for f in ("metrics.csv", "diagnostics.csv")
        ),
    ]
    return (
        m,
        selected,
        dict(
            parent=PARENT,
            code=sha(__file__),
            p3_code=sha(r.__file__),
            dependencies=p.provenance(),
            archive={f: sha(P3 / f) for f in files},
            seed=42,
            checkpoint=p.CKPT_SHA,
            arms=ARMS,
            reused=REUSE,
            trials=TRIALS,
            tolerance=r.TOL,
            guards=p.GUARDS,
        ),
    )


def archive(ids, metrics):
    mapping = {A: A, **{v: k for k, v in REUSE.items()}}
    data = {i: {} for i in ids}
    reg = {i: {k: {} for k in mapping.values()} for i in ids}
    for source, k in mapping.items():

        def load(file, keys):
            raw = [x for x in q.table(P3 / source / file) if x["image"] in data]
            if [x["image"] for x in raw] != ids:
                raise ValueError(f"P3 archive mismatch: {source}/{file}")
            return [tuple(float(x[h] or "nan") for h in keys) for x in raw]

        for i, vec, extra in zip(
            ids, load("metrics.csv", metrics), load("diagnostics.csv", p.EXTRA)
        ):
            data[i][k] = (vec, extra, ())
    for x in q.table(P3 / "regional_scene.csv"):
        if x["case"] in mapping:
            reg[x["scene"]][mapping[x["case"]]][
                x["scale"], x["zone"], x["reference"]
            ] = (
                int(x["pixels"]),
                *(float(x[key]) if x[key] else None for key in p.REG),
            )
    if any(
        len(v) != len(p.SCALES) * len(p.ZONES) * 2
        for t in reg.values()
        for v in t.values()
    ):
        raise ValueError("P3 regional coverage mismatch")
    hist = {
        (x["scene"], mapping[x["case"]]): x
        for x in q.table(P3 / "reach.csv")
        if x["case"] in mapping
    }
    if len(hist) != len(ids) * len(REUSE):
        raise ValueError("P3 dose rows missing")
    return data, reg, hist


def unit(x):
    return x / r.rms(x).clamp_min(r.EPS)


def balanced(i, g, weight):
    a = weight / 100.0
    return (1 - a) * unit(i) + a * unit(g)


def dose(y, ref):
    d = (y.astype(np.float64) - ref) / 255.0
    return float(np.sqrt(np.mean(d * d))), float(np.mean(d != 0))


def probe(models, losses, pair, device, scene, work, smoke, check, hist):
    import cv2
    from run_dcfd_frozen import source_pair, quantize
    from test_OS import forward_variant
    from rescore_qxs_test1000_rgb_paper import rgb_y
    from diagnose_lwpd_e2_gate_causality import compose_rgb_y

    _, sar8, col, (opt, sar) = source_pair(pair, device)
    valid, masks, _, _ = p.evidence(col[:, :, 0], sar8)
    zones = {
        k: torch.as_tensor(v, device=device)[None, None]
        for k, v in dict(valid=valid, **masks).items()
    }
    t = r.targets(opt, sar, losses, zones)
    graph = r.Graph(models, opt, sar)
    y = graph.x[-1].detach()
    if check:
        with torch.no_grad():
            torch.testing.assert_close(
                y,
                forward_variant(models, "original", opt, sar)[0],
                rtol=1e-6,
                atol=1e-6,
            )
    anchor, ref = compose_rgb_y(quantize(y), col)
    files = {}

    def save(k, bgr, out):
        path = work / k / "rgb" / f"{scene}.png"
        ok, encoded = cv2.imencode(".png", bgr)
        if not ok:
            raise ValueError("PNG encoding failed")
        p.atomic_rgb(path, encoded.tobytes())
        files[k] = (path, hashlib.sha256(out.tobytes()).hexdigest())

    if smoke:
        save(A, anchor, ref)
    else:
        path = q.P1 / A / "rgb" / f"{scene}.png"
        np.testing.assert_array_equal(cv2.imread(str(path)), anchor)
        files[A] = (path, hashlib.sha256(ref.tobytes()).hexdigest())
    vectors, _, scales = r.objective_vectors(y, t, losses, opt, sar)
    # S excludes intensity, keeping P3's original per-scene weights for L4.
    vectors["S"] = vectors["L4"] - vectors["I"]
    pulled = graph.pull(vectors["L4"])
    before = r.components(y, t, losses.sobel)
    fields = ("intensity", "gradient", "over", "direction", "keep")
    result_rows = []
    for k, (obj, j, u, weight) in ARMS.items():
        target = u * 1e-6
        if k in REUSE and not smoke:
            row = hist[scene, k]
            out = rgb_y(P3 / REUSE[k] / "rgb" / f"{scene}.png")
            observed, changed = dose(out, ref)
            if abs(observed - float(row["rgb_y_rms"])) > 1e-9:
                raise ValueError("P3 Y RMS drift " + scene)
            n, step, flt, cos = (
                int(row["trials"]),
                float(row["step"]),
                float(row["float_rms"]),
                row["saved_cos"],
            )
            delta = [float(row["delta_" + field]) for field in fields]
            origin = "P3"
        else:
            v = (
                vectors[obj]
                if weight is None
                else balanced(vectors["I"], vectors[obj], weight)
            )
            direction = -unit(v if j == 6 else pulled[j])
            x = graph.x[j].detach()
            scale = max(float(r.rms(x)), 1e-5)

            def render(step):
                value = graph.render(j, x + step * direction)
                bgr, out = compose_rgb_y(quantize(value), col)
                observed, changed = dose(out, ref)
                return observed, (value, bgr, out, changed)

            initial = target if j == 6 else 0.002 * scale * target / r.TARGET
            observed, step, (value, bgr, out, changed), n, _ = r.calibrate(
                render,
                initial,
                0.05 if j == 6 else 0.15 * scale,
                target=target,
                trials=TRIALS,
            )
            save(k, bgr, out)
            flt = float(r.rms(value - y))
            dy = torch.as_tensor((out.astype(np.float32) - ref) / 255.0, device=device)[
                None, None
            ]
            cos = r.cosine(dy, -v)
            after = r.components(value, t, losses.sobel)
            delta = [float(after[f] - before[f]) for f in fields]
            origin = "generated"
        result_rows.append(
            (
                scene,
                k,
                origin,
                target,
                observed,
                int(abs(observed - target) <= target * r.TOL),
                changed,
                flt,
                n,
                step,
                cos,
                *delta,
                delta[0] + 10 * delta[1],
            )
        )
    return files, result_rows


def infer(work, m, selected, workers, smoke):
    from run_dcfd_frozen import device_identity
    from train_OS import seed_everything, OpticalSARLosses
    from test_OS import load_variant_models
    from run_e2_iccr_validation import cuda_device
    from run_e2_aspr_pilot import METRICS

    seed_everything(42)
    device = cuda_device("cuda")
    losses = OpticalSARLosses().to(device).eval().requires_grad_(False)
    with torch.serialization.safe_globals([WindowsPath]):
        models, actual = load_variant_models(p.CKPT, "cuda", requested="original")
    if actual != "original":
        raise ValueError("Wrong E16 architecture")
    for model in models.values():
        model.eval().requires_grad_(False)
    ids = [row["scene"] for row in selected]
    if smoke:
        data, regions, hist = {ids[0]: {}}, {ids[0]: {}}, {}
    else:
        data, regions, hist = archive(ids, METRICS)
    for k in CASES:
        if smoke or (k != A and k not in REUSE):
            (work / k / "rgb").mkdir(parents=True)
        else:
            (work / k).mkdir()
    pending, measurements = {}, []

    def drain():
        for task in wait(pending, return_when=FIRST_COMPLETED).done:
            i = pending.pop(task)
            scores, reg, _ = task.result()
            data[i].update(scores)
            regions[i].update(reg)
            print("Scored", len(data[i]), "arms for", i, flush=True)

    with ThreadPoolExecutor(max_workers=workers, initializer=p.init_worker) as pool:
        for j, row in enumerate(selected):
            i = row["scene"]
            pair = p.image_pair(m, i)
            if not smoke and [sha(f) for f in pair] != row["source_sha256"]:
                raise ValueError("Pair changed " + i)
            files, measures = probe(
                models, losses, pair, device, i, work, smoke, j == 0, hist
            )
            measurements.extend(measures)
            pending[pool.submit(p.score_scene, pair, files, data[i].get(A))] = i
            if len(pending) >= 2 * workers:
                drain()
        while pending:
            drain()
    rows(
        work / "dose.csv",
        (
            "scene",
            "case",
            "origin",
            "target",
            "saved_rms",
            "matched",
            "changed_fraction",
            "float_rms",
            "trials",
            "step",
            "saved_cos",
            "delta_intensity",
            "delta_gradient",
            "delta_over",
            "delta_direction",
            "delta_keep",
            "delta_L0",
        ),
        measurements,
    )
    return data, regions, device_identity(device)


def contrasts():
    pairs = [(A, k) for k in ARMS]
    for obj, j in SCAN:
        pairs.extend((name(obj, j, 3000), name(obj, j, u)) for u in STEPS if u != 3000)
    for u in STEPS:
        pairs.extend(
            [
                (name("L0", 6, u), name("L4", 6, u)),
                (name("I", 6, u), name("G", 6, u)),
                (name("L4", 6, u), name("L4", 4, u)),
                (name("L4", 4, u), name("L4", 0, u)),
            ]
        )
    for u in BALANCE_STEPS:
        for kind in ("G", "S"):
            ref = name("L0" if kind == "G" else "L4", 6, u)
            for w in RATIOS:
                k = mix_id(kind, w, u)
                if w:
                    pairs.append((name("I", 6, u), k))
                pairs.append((ref, k))
                if kind == "S" and w:
                    pairs.append((mix_id("G", w, u), k))
                if u == 1500:
                    pairs.append((mix_id(kind, w, 3000), k))
    return list(dict.fromkeys(pairs))


def paired_tables(work, x, matched, passed, selected, names, dose):
    common = np.isfinite(x).all(1)
    idx = {k: i for i, k in enumerate(CASES)}
    rng = np.random.default_rng(20261220)
    stats, overview = [], []
    for band in ("all", "lt12000", "ge12000"):
        group = np.array([band == "all" or row["band"] == band for row in selected])
        if not group.any():
            continue
        for ref, k in contrasts():
            i, j = idx[ref], idx[k]
            keep = group & matched[:, i] & matched[:, j]
            delta = x[:, j] - x[:, i]
            for col, key in enumerate(names):
                values = delta[keep & common[:, col], col]
                n = len(values)
                ci = (None, None)
                if n > 1:
                    ci = np.quantile(
                        values[rng.integers(n, size=(2000, n))].mean(1), [0.025, 0.975]
                    )
                z = values * (-1 if key == "Nabf" else 1)
                stats.append(
                    (
                        band,
                        ref,
                        k,
                        key,
                        n,
                        values.mean() if n else None,
                        *ci,
                        (z > 0).sum(),
                        (z < 0).sum(),
                    )
                )
        focus = ["MI", "FMI", "Qabf", "Nabf", "VIF", "SCD", "SSIM", "MS_SSIM"]
        for k, j in list(idx.items())[1:]:
            keep = group & matched[:, j]
            delta = x[:, j] - x[:, 0]
            vals = []
            for key in focus:
                col = names.index(key)
                v = delta[keep & common[:, col], col]
                vals.append(v.mean() if len(v) else None)
            core = [names.index(key) for key in ("MI", "Qabf", "Nabf", "VIF")]
            eligible = keep & common[:, core].all(1)
            joint = eligible & (delta[:, core] * [1, 1, -1, 1] > 0).all(1)
            records = [dose[row["scene"], k] for b, row in zip(group, selected) if b]
            avg = lambda col: np.mean([float(rec[col]) for rec in records])
            overview.append(
                (
                    band,
                    k,
                    group.sum(),
                    keep.sum(),
                    (group & ~passed[:, j]).sum(),
                    eligible.sum(),
                    joint.sum(),
                    (joint & passed[:, j]).sum(),
                    avg("saved_rms"),
                    avg("float_rms"),
                    avg("changed_fraction"),
                    sum(float(rec["delta_L0"]) < 0 for rec in records),
                    *vals,
                )
            )
    rows(
        work / "matched_pairs.csv",
        (
            "band",
            "control",
            "candidate",
            "metric",
            "matched_n",
            "delta",
            "ci_low",
            "ci_high",
            "wins",
            "losses",
        ),
        stats,
    )
    rows(
        work / "overview.csv",
        (
            "band",
            "case",
            "total",
            "matched",
            "guard_fail_or_missing",
            "joint_eligible",
            "joint_wins",
            "joint_wins_safe",
            "mean_saved_rms",
            "mean_float_rms",
            "changed_fraction",
            "L0_down",
            *("delta_" + k for k in focus),
        ),
        overview,
    )


def reports(work, selected, data, regions):
    from run_e2_aspr_pilot import summarize, METRICS

    ids = [r["scene"] for r in selected]
    passed = q.guards(work, ids, CASES, regions)
    outputs = {k: [data[i][k] for i in ids] for k in CASES}
    means = summarize(
        work, ids, outputs, contrasts(), diagnostic_fields=(), source_metrics=p.EXTRA
    )
    write(work / "registry_metrics.json", means)
    x = np.array([[data[i][k][0] for k in CASES] for i in ids], float)
    dose = {(row["scene"], row["case"]): row for row in q.table(work / "dose.csv")}
    matched = np.array(
        [[k == A or bool(int(dose[i, k]["matched"])) for k in CASES] for i in ids]
    )
    paired_tables(work, x, matched, passed, selected, list(METRICS), dose)
    # Fixed paired comparison on a common set of scenes across all doses of each direction.
    tradeoff = []
    for obj, j in SCAN:
        positions = [CASES.index(name(obj, j, u)) for u in STEPS]
        for band in ("all", "lt12000", "ge12000"):
            subset = np.array(
                [band == "all" or row["band"] == band for row in selected]
            )
            if not subset.any():
                continue
            for col, metric in enumerate(METRICS):
                keep = (
                    subset
                    & matched[:, positions].all(1)
                    & np.isfinite(x[:, :, col]).all(1)
                )
                for u, index in zip(STEPS, positions):
                    gain = x[keep, index, col] - x[keep, 0, col]
                    tradeoff.append(
                        (
                            band,
                            obj,
                            r.SITES[j],
                            u,
                            metric,
                            len(gain),
                            gain.mean() if len(gain) else None,
                        )
                    )
    rows(
        work / "step_curve.csv",
        ("band", "objective", "site", "rms_micro", "metric", "common_n", "delta"),
        tradeoff,
    )
    print("Minimum matched count", matched.sum(0).min(), "/", len(ids), flush=True)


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
    group = "QXS-CDDFUSE-P4-BALANCE-" + digest[:12]
    means = p.read(output / "registry_metrics.json")
    entries = []
    for k, scores in means.items():
        entries.append(
            dict(
                id=f"{group}-{k}",
                comparable_group=group,
                method="P4 diagnostic " + k,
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "smoke", "all", "register"))
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    parser.add_argument("--metric-profile", choices=["paper"], default="paper")
    args = parser.parse_args()
    smoke = args.mode == "smoke"
    m, selected, spec = prepare(smoke)
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    output = ROOT / (("smoke_" + uuid4().hex[:12]) if smoke else "eval_" + digest[:12])
    if args.mode == "register":
        register(output, digest)
        return
    from run_e2_iccr_validation import cuda_device

    if sha(p.CKPT) != p.CKPT_SHA:
        raise ValueError("Wrong E16")
    print("Ready", cuda_device("cuda"), len(selected), "scenes", output, flush=True)
    if args.mode == "preflight":
        return
    work = p.stage_dir(output)
    write(work / "protocol.json", spec)
    custom = work / "selected_split_manifest.json"
    write(
        custom,
        dict(
            dataset="QXS-SAROPT",
            optical_dir=m["optical_dir"],
            sar_dir=m["sar_dir"],
            source_manifest=p.MANIFEST.as_posix(),
            source_manifest_sha256=p.SPLIT_SHA,
            splits=dict(train=[], val=[r["scene"] for r in selected], test=[]),
        ),
    )
    data, regions, device = infer(work, m, selected, args.workers, smoke)
    reports(work, selected, data, regions)
    write(
        work / "run_metadata.json",
        dict(
            mode="smoke" if smoke else "val160",
            protocol_sha256=digest,
            checkpoint=p.CKPT.as_posix(),
            checkpoint_sha256=p.CKPT_SHA,
            split="val",
            selected_sha256=sha(custom),
            selected=selected,
            device=device,
            metric_profile="paper",
            output_policy="saved_rgb_uint8_then_y",
            baseline_rgb=(q.P1 / A / "rgb").as_posix(),
            baseline_metrics=(P3 / A).as_posix(),
            p3_results=P3.as_posix(),
            common_finite_counts={
                k: len(selected) - len(v)
                for k, v in read(work / "excluded_scene_ids.json").items()
            },
        ),
    )
    work.rename(output)
    print("Results:", output, flush=True)
    if not smoke:
        register(output, digest)


if __name__ == "__main__":
    main()
