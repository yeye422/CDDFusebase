"""P2-C: matched spatial interventions on the frozen original E16."""

import argparse
import hashlib
import json
from pathlib import Path, WindowsPath
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from uuid import uuid4
import run_cddfuse_conditional_p2 as q
from run_cddfuse_conditional_p1 import rows, read, write, sha
import numpy as np
import torch

p = q.p
ROOT = Path("test_result/cddfuse_local_p2c_v1")
LOCK = "46230ee9b4b640cbbe092cf1f4650f114f1a094864b4bd6c1eec7eea2e287f67"
P2 = q.ROOT / ("eval_" + LOCK[:12])
A = p.BASELINE
C1, C2 = "b15_d64", "b24_d96"
REFS = (A, C1, C2, "b24", "d96")
C3, C4, C5, C6, C9 = (
    "c3_protect",
    "c4_texture",
    "c5_conflict",
    "c6_joint",
    "c9_residual",
)
R6 = ("c7_shift1", "c7_shift2")
R9 = ("c9_shift1", "c9_shift2")
U9 = "c9_uniform"
NEW = (C3, C4, C5, C6, *R6, C9, *R9, U9)
ALL = REFS + NEW
SEED = 20261218
STRENGTH = (0.024, 0.096)


def prepare(smoke):
    m, selected, doses = q.prepare(smoke)
    meta = read(P2 / "run_metadata.json")
    protocol = read(P2 / "protocol.json")
    if (
        meta["protocol_sha256"] != LOCK
        or meta["checkpoint_sha256"] != p.CKPT_SHA
        or meta["metric_profile"] != "paper"
        or meta["output_policy"] != "saved_rgb_uint8_then_y"
        or meta["mode"] != "val160"
        or protocol["plan_sha256"] != q.LOCK
        or sha(q.__file__) != protocol["code"]
        or protocol["doses"] != doses
        or sha(P2 / "selected_split_manifest.json") != meta["selected_sha256"]
    ):
        raise ValueError("P2 protocol mismatch")
    if (
        not smoke
        and [r["scene"] for r in selected]
        != read(P2 / "selected_split_manifest.json")["splits"]["val"]
    ):
        raise ValueError("P2 scene order mismatch")
    refs = [
        P2 / "region_guards.csv",
        P2 / "run_metadata.json",
        P2 / "protocol.json",
        *(P2 / k / f for k in REFS for f in ("metrics.csv", "diagnostics.csv")),
    ]
    spec = dict(
        parent=LOCK,
        code=sha(__file__),
        dependencies=p.provenance(),
        p2_code=sha(q.__file__),
        references={f.relative_to(P2).as_posix(): sha(f) for f in refs},
        seed=SEED,
        cases=ALL,
        c8_alias=C2,
        branch_rms_fraction=STRENGTH,
        guards=p.GUARDS,
    )
    return m, selected, doses, spec


def masks(opt, sar):
    import cv2

    valid, zones, _, stats = p.evidence(opt, sar)
    if not stats:
        raise ValueError("Insufficient source support")

    def spread(name):
        seed = zones[name].astype(np.float32)
        return cv2.GaussianBlur(
            cv2.dilate(seed, np.ones((3, 3), np.uint8)), (0, 0), 1.2
        )

    # A one-pixel shared-edge halo and a soft transition outside it.
    protect = np.maximum(
        spread("shared"),
        cv2.dilate(zones["shared"].astype(np.float32), np.ones((3, 3), np.uint8)),
    )
    free = np.clip(1.0 - protect, 0.0, 1.0) * valid
    return np.stack(
        [
            free,
            free * (0.35 + 0.65 * spread("disagreement")),
            free * (0.35 + 0.65 * spread("fine_texture")),
            free * spread("sar_private"),
            free * spread("opt_private"),
        ]
    )


def shifts(i, shape):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, int(i)]))
    return [tuple(int(rng.integers(n // 4, 3 * n // 4)) for n in shape) for _ in R6]


def orthogonal(source, other):
    # At each pixel use only channels perpendicular to the attenuated source.
    proj = (other * source).sum(1, keepdim=True) / source.square().sum(
        1, keepdim=True
    ).clamp_min(1e-12)
    residual = other - proj * source
    norm = lambda x: x.square().sum(1, keepdim=True).sqrt()
    return residual * torch.minimum(
        torch.ones_like(proj), norm(source) / norm(residual).clamp_min(1e-8)
    )


def rms(x):
    return x.square().mean().sqrt()


def matched(delta, target):
    norm = rms(delta)
    if norm.item() <= 1e-10:
        raise ValueError("Empty correction mask")
    return delta * (target / norm)


def local_deltas(features, weights, offsets):
    bo, do, bs, ds = features
    targets = (rms(bo) * STRENGTH[0], rms(ds) * STRENGTH[1])
    rb, rd = orthogonal(bo, bs), orthogonal(ds, do)

    def arm(k, m, residual=False):
        free, conflict, texture, sar_only, opt_only = m
        b, d = (-free * bo, -free * ds) if k == C3 else (-conflict * bo, -texture * ds)
        if residual:
            b = b + 0.5 * sar_only * rb
            d = d + 0.5 * opt_only * rd
        return (
            torch.zeros_like(bo) if k == C4 else matched(b, targets[0]),
            torch.zeros_like(ds) if k == C5 else matched(d, targets[1]),
        )

    for k in (C3, C4, C5, C6, C9):
        yield k, arm(k, weights, k == C9)
    for index, offset in enumerate(offsets):
        rolled = torch.roll(weights, offset, (-2, -1))
        yield R6[index], arm(R6[index], rolled)
        yield R9[index], arm(R9[index], rolled, True)
    yield U9, arm(U9, torch.ones_like(weights), True)


@torch.inference_mode()
def predict(models, opt, sar, weights, offsets, check, controls):
    from train_OS import encode_source_pair
    from test_OS import forward_variant

    bo, do, bs, ds = features = encode_source_pair(models["encoder"], opt, sar)
    base, detail = bo + bs, do + ds

    def decode(b, d):
        out = models["decoder"](opt, models["base_fuse"](b), models["detail_fuse"](d))[
            0
        ]
        if not torch.isfinite(out).all():
            raise ValueError("Nonfinite output")
        return out

    for k, (b, d) in controls.items():
        out = decode(bo * (1 - b) + bs, do + ds * (1 - d))
        if check and k == A:
            torch.testing.assert_close(
                out,
                forward_variant(models, "original", opt, sar)[0],
                rtol=1e-6,
                atol=1e-6,
            )
        yield k, out, None
    for k, (db, dd) in local_deltas(features, weights, offsets):
        b, d = base + db, detail + dd
        actual = [float(rms(b - base) / rms(bo)), float(rms(d - detail) / rms(ds))]
        expected = [0.0 if k == C4 else STRENGTH[0], 0.0 if k == C5 else STRENGTH[1]]
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=1e-8)
        yield k, decode(b, d), actual


def archived(ids, names):
    data = {i: {} for i in ids}
    for k in REFS:

        def values(filename, keys):
            rr = [r for r in q.table(P2 / k / filename) if r["image"] in data]
            if [r["image"] for r in rr] != ids:
                raise ValueError("P2 metrics mismatch")
            return [tuple(float(r[j] or "nan") for j in keys) for r in rr]

        for i, v, t in zip(
            ids, values("metrics.csv", names), values("diagnostics.csv", p.EXTRA)
        ):
            data[i][k] = (v, t, ())
    return data


def infer(work, m, selected, doses, workers, smoke, names):
    import cv2
    from run_dcfd_frozen import source_pair, quantize, device_identity
    from train_OS import seed_everything
    from test_OS import load_variant_models
    from run_e2_iccr_validation import cuda_device
    from diagnose_lwpd_e2_gate_causality import compose_rgb_y
    from rescore_qxs_test1000_rgb_paper import rgb_y

    seed_everything(42)
    device = cuda_device("cuda")
    with torch.serialization.safe_globals([WindowsPath]):
        models, actual = load_variant_models(p.CKPT, "cuda", requested="original")
    if actual != "original":
        raise ValueError(actual)
    for model in models.values():
        model.eval().requires_grad_(False)
    ids = [r["scene"] for r in selected]
    data = {ids[0]: {}} if smoke else archived(ids, names)
    pending, regions, exposures = {}, {}, []

    def drain():
        for f in wait(pending, return_when=FIRST_COMPLETED).done:
            i, measure = pending.pop(f)
            scores, regions[i], yd = f.result()
            data[i].update(scores)
            for k, (amount, offset) in measure.items():
                exposures.append((i, k, *amount, *offset, yd[k]))
            print("Scored", len(regions), "/", len(ids), i, flush=True)

    with ThreadPoolExecutor(max_workers=workers, initializer=p.init_worker) as pool:
        for ix, r in enumerate(selected):
            i = r["scene"]
            pair = p.image_pair(m, i)
            if not smoke and [sha(f) for f in pair] != r["source_sha256"]:
                raise ValueError("Changed pair " + i)
            _, s, col, (opt, sar) = source_pair(pair, device)
            weights = torch.as_tensor(masks(col[:, :, 0], s), device=device)
            offsets = shifts(i, s.shape)
            r["offsets"] = offsets
            controls = {k: doses[k] for k in REFS} if smoke or ix == 0 else {}
            files, measure = {}, {}
            if not smoke:
                anchor = q.P1 / A / "rgb" / f"{i}.png"
                files[A] = (anchor, hashlib.sha256(rgb_y(anchor).tobytes()).hexdigest())
            for k, out, amount in predict(
                models, opt, sar, weights, offsets, ix == 0, controls
            ):
                bgr, y = compose_rgb_y(quantize(out), col)
                if k in REFS and not smoke:
                    saved = (q.P1 if k == A else P2) / k / "rgb" / f"{i}.png"
                    np.testing.assert_array_equal(
                        cv2.imread(str(saved)), bgr, err_msg=f"Reference drift {k}"
                    )
                    continue
                path = work / k / "rgb" / f"{i}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                ok, encoded = cv2.imencode(".png", bgr)
                if not ok:
                    raise ValueError("PNG encoding failed")
                p.atomic_rgb(path, encoded.tobytes())
                files[k] = (path, hashlib.sha256(y.tobytes()).hexdigest())
                if amount is not None:
                    offset = next(
                        (
                            offsets[j]
                            for j in range(len(offsets))
                            if k in (R6[j], R9[j])
                        ),
                        (0, 0),
                    )
                    measure[k] = (amount, offset)
            pending[pool.submit(p.score_scene, pair, files, data[i].get(A))] = (
                i,
                measure,
            )
            if len(pending) >= workers * 2:
                drain()
        while pending:
            drain()
    rows(
        work / "exposure.csv",
        (
            "scene",
            "case",
            "base_relative_rms",
            "detail_relative_rms",
            "dy",
            "dx",
            "saved_y_delta_rms",
        ),
        sorted(exposures),
    )
    return data, regions, device_identity(device)


def guard_report(work, ids, regions, smoke):
    cases = ALL if smoke else (A, *NEW)
    q.guards(work, ids, cases, regions)
    records = q.table(work / "region_guards.csv")
    if not smoke:
        records.extend(
            r for r in q.table(P2 / "region_guards.csv") if r["case"] in REFS[1:]
        )
    lookup = {
        (r["scene"], r["case"], r["scale"], r["zone"], r["source"], r["metric"]): r
        for r in records
    }
    if len(records) != len(lookup) or len(lookup) != len(ids) * len(ALL) * len(
        p.GUARDS
    ):
        raise ValueError("Guard coverage mismatch")
    by_case = {}
    for k in ALL:
        bad, missing = set(), set()
        for i in ids:
            for sc, z, src, key, _ in p.GUARDS:
                r = lookup[i, k, sc, z, src, key]
                if not r["delta"] or not np.isfinite(float(r["delta"])):
                    missing.add(i)
                elif r["pass"] != "True":
                    bad.add(i)
        by_case[k] = (len(bad), len(missing), len(set(ids) - bad - missing))
    rows(work / "region_guards.csv", tuple(records[0]), (r.values() for r in records))
    rows(
        work / "guard_summary.csv",
        ("case", "violations", "missing", "pass"),
        ((k, *v) for k, v in by_case.items()),
    )
    rows(
        work / "regional_scene.csv",
        ("scene", "case", "scale", "zone", "reference", "pixels", *p.REG),
        (
            (i, k, *tag, *value)
            for i in ids
            for k in cases
            for tag, value in regions[i][k].items()
        ),
    )
    return by_case


def screen(work, summary, guards, n):
    contrasts = {
        (r["control"], r["candidate"], r["metric"]): r
        for r in q.table(work / "paired_comparison.csv")
    }
    checks = []
    for k, refs in ((C6, (C2, *R6)), (C9, (C2, C6, U9, *R9))):

        def check(ref, key, col, op, threshold):
            r = contrasts[ref, k, key]
            value = float(r[col]) if r[col] else None
            ok = (
                value is not None
                and int(r["common_count"]) == n
                and (value >= threshold if op == ">=" else value <= threshold)
            )
            checks.append((k, ref, key, col, op, threshold, value, ok))

        for key, floor in {"MI": 0.0, "Qabf": 0.001, "VIF": 0.0015}.items():
            check(A, key, "candidate_minus_control", ">=", floor)
        check(A, "Nabf", "candidate_minus_control", "<=", -0.12 * summary[A]["Nabf"])
        for key in ("FMI", "SCD"):
            check(A, key, "ci_low", ">=", -q.LIMITS[key])
        for ref in refs:
            for key in ("Qabf", "VIF"):
                check(ref, key, "ci_low", ">=", 1e-10)
        checks.append(
            (
                k,
                A,
                "structure",
                "complete_pass",
                ">=",
                n,
                guards[k][2],
                guards[k][2] == n,
            )
        )
    rows(
        work / "screen.csv",
        ("case", "control", "metric", "stat", "op", "threshold", "value", "pass"),
        checks,
    )
    verdict = {
        k: (
            "smoke_only"
            if n == 1
            else "advance" if all(r[-1] for r in checks if r[0] == k) else "review"
        )
        for k in (C6, C9)
    }
    write(work / "screen.json", verdict)
    print("Screen", verdict, flush=True)


def reports(work, selected, data, regions, smoke):
    from run_e2_aspr_pilot import summarize, METRICS

    ids = [r["scene"] for r in selected]
    guards = guard_report(work, ids, regions, smoke)
    for k in ALL:
        (work / k).mkdir(exist_ok=True)
    pairs = [(A, k) for k in ALL[1:]] + [(r, k) for r in (C1, C2) for k in NEW]
    pairs += [
        ("d96", C4),
        ("b24", C5),
        (C3, C6),
        (C4, C6),
        (C5, C6),
        (C6, C9),
        (U9, C9),
    ]
    pairs += [(r, C6) for r in R6] + [(r, C9) for r in R9]
    outputs = {k: [data[i][k] for i in ids] for k in ALL}
    means = summarize(
        work, ids, outputs, pairs, diagnostic_fields=(), source_metrics=p.EXTRA
    )
    write(work / "registry_metrics.json", means)
    values = np.asarray([[data[i][k][0] for k in ALL] for i in ids], float)
    common = np.isfinite(values).all(1)
    groups = [
        ("all", r["stratum"], r["band"], r["band"] + "/" + r["stratum"])
        for r in selected
    ]
    results = []
    for ref, k in pairs:
        diff = values[:, ALL.index(k)] - values[:, ALL.index(ref)]
        for label in dict.fromkeys(z for g in groups for z in g):
            group = np.asarray([label in g for g in groups])
            for j, name in enumerate(METRICS):
                delta = diff[group & common[:, j], j]
                better = delta * (-1 if name == "Nabf" else 1)
                results.append(
                    (
                        label,
                        ref,
                        k,
                        name,
                        len(delta),
                        delta.mean() if len(delta) else None,
                        np.median(delta) if len(delta) else None,
                        (better > 0).sum(),
                        (better < 0).sum(),
                    )
                )
    rows(
        work / "by_group.csv",
        (
            "group",
            "control",
            "candidate",
            "metric",
            "n",
            "mean_delta",
            "median_delta",
            "wins",
            "losses",
        ),
        results,
    )
    screen(work, means, guards, len(ids))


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
    group = "QXS-CDDFUSE-P2C-LOCAL-" + digest[:12]
    means = p.read(output / "registry_metrics.json")
    entries = []
    for k, scores in means.items():
        entries.append(
            dict(
                id=f"{group}-{k}",
                comparable_group=group,
                method="P2C local " + k,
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
    m, selected, doses, spec = prepare(smoke)
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    output = ROOT / (("smoke_" + uuid4().hex[:12]) if smoke else "eval_" + digest[:12])
    if args.mode == "register":
        register(output, digest)
        return
    from run_e2_iccr_validation import cuda_device
    from run_e2_aspr_pilot import METRICS

    if sha(p.CKPT) != p.CKPT_SHA:
        raise ValueError("Wrong checkpoint")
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
    data, regions, device = infer(
        work, m, selected, doses, args.workers, smoke, METRICS
    )
    reports(work, selected, data, regions, smoke)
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
            parent=P2.as_posix(),
            baseline_rgb=(q.P1 / A / "rgb").as_posix(),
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
