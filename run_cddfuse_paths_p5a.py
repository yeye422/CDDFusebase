"""P5-A. Frozen input-to-branch attribution on QXS validation scenes."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import torch
import run_cddfuse_ratio_p4d2_resume as exp
from diagnose_lwpd_e2_gate_causality import compose_rgb_y
from test_OS import forward_variant
from utils.Evaluator import PaperEvaluator

d, p = exp.d, exp.d.p
ROOT = Path("test_result/cddfuse_paths_p5a_v1")
SEED = 20261217
HASHES = {
    "R0": "200bb0b3559b37173eeb7fbfb7cfe72cece3f459adeb5e515977cde9abdbfa6f",
    "R5": "d4167ab9eb9c65c8d1514485e0cc512f6d0e80f34cef19a24798ad4f6323f624",
}


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def protocol(smoke):
    m, valid, excluded, _ = p.split_info()
    _, prior, _ = p.cohort()
    old = p.read(p.P0)
    recipe = p.read(exp.ROOT / "protocol.json")
    if digest(recipe) != exp.LOCK or tuple(d.METRICS) != tuple(
        PaperEvaluator.METRIC_NAMES
    ):
        raise ValueError("Parent protocol or paper metric order changed")
    excluded.update(prior)
    excluded.update(old["candidate_scene_ids"])
    excluded.update(old["exclusions"]["excluded_in_val"])
    excluded.add("4666")
    for group in recipe["cohorts"].values():
        excluded.update(map(str, group))
    pool = sorted(set(valid) - excluded, key=int)
    ids = (
        ["4666"]
        if smoke
        else np.random.default_rng(SEED).choice(pool, 64, replace=False).tolist()
    )
    files = [
        Path(__file__),
        Path("net.py"),
        Path("train_OS.py"),
        Path("test_OS.py"),
        Path("utils/Evaluator.py"),
        Path("diagnose_lwpd_e2_gate_causality.py"),
    ]
    files.extend(Path(mod.__file__) for mod in (exp, exp.exp, d, p))
    files.extend(map(Path, ["run_dcfd_frozen.py", "run_e2_aspr_pilot.py"]))
    return m, dict(
        ids=ids,
        seed=SEED,
        pool=len(pool),
        excluded=sorted(set(valid) & excluded, key=int),
        checkpoint_hashes=HASHES,
        epoch=7,
        parent=exp.LOCK,
        source_manifest=p.SPLIT_SHA,
        code={x.name: p.sha(x) for x in files},
        metric_profile="paper",
        output_policy="saved_rgb_uint8_then_y",
    )


def layout(o, s):
    valid, z, refs, _ = p.evidence(o, s)
    safe = valid & (s > 6) & (s < 249) & (o > 6) & (o < 249)
    kernel = np.ones((9, 9), np.uint8)
    allowed = cv2.erode(safe.astype(np.uint8), kernel).astype(bool)
    allowed[:12] = allowed[-12:] = False
    allowed[:, :12] = allowed[:, -12:] = False
    strength = sum(r[2] for r in refs["coarse"])
    cost = cv2.blur(strength, (9, 9))
    centers = []
    for _ in range(4):
        if not allowed.any():
            break
        y, x = map(
            int, np.unravel_index(np.where(allowed, cost, np.inf).argmin(), s.shape)
        )
        centers.append([y, x])
        allowed[max(y - 20, 0) : y + 21, max(x - 20, 0) : x + 21] = False
    private = z["sar_private"] & safe
    return (
        dict(
            centers=centers,
            flat_score=[float(cost[y, x]) for y, x in centers],
            private_pixels=int(private.sum()),
        ),
        private,
    )


def probes(s, info, private):
    y, x = np.mgrid[-4:5, -4:5]
    patterns = [
        ("point", 0, np.exp(-(x * x + y * y) / 1.28)),
        ("line", 0, np.exp(-x * x / 0.98) * (abs(y) <= 3)),
        ("line", 1, np.exp(-y * y / 0.98) * (abs(x) <= 3)),
    ]
    for seed in (13, 29, 47):
        g = np.random.default_rng(seed).normal(size=x.shape)
        r = np.fft.fftfreq(9)
        freq = np.hypot(r[:, None], r)
        patterns.append(
            (
                "grain",
                seed,
                np.fft.ifft2(np.fft.fft2(g) * ((freq >= 0.2) & (freq <= 0.45))).real,
            )
        )
    if info["centers"]:
        mask = np.zeros_like(s, bool)
        for y, x in info["centers"]:
            mask[y - 4 : y + 5, x - 4 : x + 5] = True
        for name, seed, t in patterns:
            t = t - t.mean()
            a = np.zeros_like(s, float)
            for y, x in info["centers"]:
                a[y - 4 : y + 5, x - 4 : x + 5] = t / np.linalg.norm(t) * 6
            yield name, seed, a, mask
    if private.sum() >= 32:
        src = s.astype(float)
        band = cv2.GaussianBlur(src, (0, 0), 0.9) - cv2.GaussianBlur(src, (0, 0), 2.4)
        a = np.where(private, band, 0)
        if np.abs(a).max() > 1e-6:
            yield "private", 0, a / np.abs(a).max() * 6, private


def effects(f, b, h, bh):
    cb = ((b - f) + (bh - h)) * 0.5
    cd = ((h - f) + (bh - b)) * 0.5
    total = bh - f
    err = np.abs(cb + cd - total).max()
    if not err <= 2e-7:
        raise ArithmeticError("Signed closure failed")
    return cb, cd, bh - b - h + f, total, float(err)


def measures(dx, mask, cb, cd, inter, total, opt, optical_dx):
    e = np.sum(dx * dx)
    if e <= 0:
        raise ValueError("Empty perturbation")
    out = {}
    for k, v in zip(
        ("base", "detail", "interaction", "sar", "opt"), (cb, cd, inter, total, opt)
    ):
        source = optical_dx if k == "opt" else dx
        energy = np.sum(source**2)
        out[k + "_proj"] = (v * source).sum() / energy
        out[k + "_gain"] = np.sqrt((v**2).sum() / energy)
        out[k + "_outside"] = np.sqrt((v[~mask] ** 2).sum() / energy)
    out["cross"] = (cb * cd).sum() / e
    denom = out["base_gain"] ** 2 + out["detail_gain"] ** 2
    out["base_fraction"] = out["base_gain"] ** 2 / denom if denom > 1e-14 else np.nan
    if not np.isclose(
        out["sar_gain"] ** 2, denom + 2 * out["cross"], atol=1e-7, rtol=1e-5
    ):
        raise ArithmeticError("Energy closure failed")
    return out


def array(t):
    return t[0, 0].cpu().numpy().astype(np.float64)


@torch.inference_mode()
def scene(models, pair, info, path, device):
    _, s, col, (opt, sar) = d.source_pair(pair, device)
    current, private = layout(col[:, :, 0], s)
    if current != info:
        raise ValueError("Input layout changed")
    enc = models["encoder"]
    dec = lambda o, b, h: models["decoder"](o, b, h)[0]
    bo, do, bs, ds = d.train.encode_source_pair(enc, opt, sar)
    base = models["base_fuse"](bo + bs)
    detail = models["detail_fuse"](do + ds)
    f = dec(opt, base, detail)
    ref = forward_variant(models, "original", opt, sar)[0]
    torch.testing.assert_close(f, ref, rtol=0, atol=1e-6)
    bgr, y = compose_rgb_y(d.quantize(ref), col)
    p.atomic_rgb(path, cv2.imencode(".png", bgr)[1].tobytes())
    vec, extra, _ = p.score_one(path, pair, hashlib.sha256(y.tobytes()).hexdigest())
    f0 = array(f)

    def replace(x):
        b, h, _ = enc(x)
        b = models["base_fuse"](bo + b)
        h = models["detail_fuse"](do + h)
        return (
            array(dec(opt, b, detail)),
            array(dec(opt, base, h)),
            array(dec(opt, b, h)),
        )

    blank = max(float(np.abs(v - f0).max()) for v in replace(sar))
    if blank > 1e-6:
        raise ArithmeticError("Nonzero blank")
    rows = []
    for kind, seed, a, mask in probes(s, info, private):
        for scale in (1.0, 0.5):
            for sign in (1, -1):
                delta = torch.tensor(
                    a * scale * sign / 255, dtype=torch.float32, device=device
                )[None, None]
                sp, op = sar + delta, opt + delta
                if any(bool(((v < 0) | (v > 1)).any()) for v in (sp, op)):
                    raise ValueError("Clipped perturbation")
                dx = array(sp - sar)
                optical_dx = array(op - opt)
                np.testing.assert_allclose(optical_dx, dx, atol=1e-7, rtol=0)
                b, h, bh = replace(sp)
                if not rows:
                    np.testing.assert_allclose(
                        bh,
                        array(forward_variant(models, "original", opt, sp)[0]),
                        atol=1e-6,
                        rtol=0,
                    )
                cb, cd, inter, total, err = effects(f0, b, h, bh)
                optical = array(forward_variant(models, "original", op, sar)[0]) - f0
                stats = measures(dx, mask, cb, cd, inter, total, optical, optical_dx)
                if not np.isfinite(
                    [v for k, v in stats.items() if k != "base_fraction"]
                ).all():
                    raise ArithmeticError("Nonfinite response")
                rows.append(
                    dict(
                        kind=kind,
                        seed=seed,
                        scale=scale,
                        sign=sign,
                        pixels=int(mask.sum()),
                        clipped=0,
                        input_rms_dn=np.sqrt(np.mean(dx[mask] ** 2)) * 255,
                        closure=err,
                        **stats,
                    )
                )
    return (vec, extra, ()), rows, blank


def table(path, records):
    if not records:
        raise ValueError(f"No usable observations for {path}")
    p.rows(path, list(records[0]), [list(r.values()) for r in records])


def analyze(work, records):
    table(work / "trials.csv", records)
    groups = defaultdict(list)
    for row in records:
        groups[tuple(row[k] for k in ("scene", "arm", "kind", "scale"))].append(row)
    keys = list(records[0])[list(records[0]).index("base_proj") :]
    means = {
        idx: {k: np.mean([r[k] for r in values]) for k in keys}
        for idx, values in groups.items()
    }
    for (i, arm, kind, scale), v in means.items():
        g = means.get((i, arm, "grain", scale))
        for channel in ("sar", "base", "detail", "opt"):
            den = g[channel + "_gain"] if g else 0
            v[channel + "_selectivity"] = (
                v[channel + "_proj"] / den if den > 1e-6 else np.nan
            )
        for k in ("base_fraction", "sar_gain", "sar_proj", "opt_proj"):
            v[k + "_half_minus_full"] = (
                means[i, arm, kind, 0.5][k] - means[i, arm, kind, 1.0][k]
            )
    table(
        work / "by_scene.csv",
        [
            dict(scene=i, arm=k, kind=t, scale=a, **v)
            for (i, k, t, a), v in means.items()
        ],
    )
    summary = []
    for t, a in sorted({(t, a) for i, k, t, a in means}):
        ids = sorted({i for i, k, kind, scale in means if (kind, scale) == (t, a)})
        for key in next(iter(means.values())):
            if key.endswith("_half_minus_full") and a != 1:
                continue
            x = np.array([[means[i, k, t, a][key] for k in HASHES] for i in ids])
            x = x[np.isfinite(x).all(axis=1)]
            n = len(x)
            z = np.column_stack((x, x[:, 1] - x[:, 0]))
            result = dict(kind=t, scale=a, metric=key, n=n)
            if n > 1:
                boot = z[np.random.default_rng(SEED).integers(n, size=(2000, n))].mean(
                    axis=1
                )
                lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
            for j, label in enumerate(("R0", "R5", "delta")):
                result[label] = z[:, j].mean() if n else None
                result[label + "_low"] = lo[j] if n > 1 else None
                result[label + "_high"] = hi[j] if n > 1 else None
            summary.append(result)
    table(work / "path_summary.csv", summary)


def register(out, token, spec):
    custom = out / "selected_split_manifest.json"
    scores = out / "registry_metrics.json"
    meta = p.read(out / "run_metadata.json")
    if (
        meta["protocol"] != token
        or meta["manifest_sha256"] != p.sha(custom)
        or p.read(custom)["splits"]["val"] != spec["ids"]
    ):
        raise ValueError("Result identity mismatch")
    for name, h in meta["artifacts"].items():
        if p.sha(out / name) != h:
            raise ValueError(f"Changed result {name}")
    group = "QXS-P5A-E7-" + token[:12]
    entries = []
    for k, metrics in p.read(scores).items():
        entries.append(
            dict(
                id=group + "-" + k,
                comparable_group=group,
                method="P5A direct " + k + " E7",
                task="diagnostic",
                status="validation_complete",
                dataset="QXS-SAROPT",
                split="val",
                offset=0,
                sample_count=len(spec["ids"]),
                split_manifest=custom.as_posix(),
                split_manifest_sha256=p.sha(custom),
                checkpoint=d.ckpt(exp.ROOT, k, 7).as_posix(),
                checkpoint_sha256=HASHES[k],
                result_dir=(out / k).as_posix(),
                raw_metrics=(out / k / "metrics.csv").as_posix(),
                metadata_path=(out / "run_metadata.json").as_posix(),
                metrics=metrics,
                metric_profile="paper",
                output_policy="saved_rgb_uint8_then_y",
                metric_source=dict(
                    type="json_paths",
                    path=scores.as_posix(),
                    paths={h: [k, h] for h in metrics},
                ),
            )
        )
    d.register_many(entries)


def run(args):
    smoke = args.mode == "smoke"
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = d.cuda_device(args.device)
    m, spec = protocol(smoke)
    ids = spec["ids"]
    print("pool", spec["pool"], "selected", len(ids), flush=True)
    for k, h in HASHES.items():
        if p.sha(d.ckpt(exp.ROOT, k, 7)) != h:
            raise ValueError("Wrong weights " + k)
    if args.mode == "check":
        return
    inputs = {}
    for i in ids:
        pair = p.image_pair(m, i)
        info, _ = layout(*p.sources(*pair))
        inputs[i] = dict(layout=info, sha=[p.sha(path) for path in pair])
    spec.update(
        inputs=inputs,
        device=d.device_identity(device),
        numpy=np.__version__,
        opencv=cv2.__version__,
    )
    token = digest(spec)
    out = ROOT / ("smoke_" + uuid4().hex if smoke else token[:12])
    print(out, flush=True)
    if not out.exists():
        work = out.with_name("." + out.name + "-pending")
        work.mkdir(parents=True, exist_ok=True)
        plan = work / "plan.json"
        if plan.exists() and digest(p.read(plan)) != token:
            raise ValueError("Staging conflict")
        if not plan.exists():
            p.write(plan, spec)
        results, records, blanks = {}, [], {}
        for k, h in HASHES.items():
            models = d.train.build_models(device, "old_baseline")
            d.train.load_model_weights(models, exp.check_checkpoint(k, 7, h))
            for model in models.values():
                model.eval().requires_grad_(False)
            folder = work / k
            (folder / "rgb").mkdir(parents=True, exist_ok=True)
            results[k] = []
            for j, i in enumerate(ids):
                path = folder / "rgb" / (i + ".png")
                cache = folder / (i + ".json")
                if not cache.exists():
                    if path.exists():
                        path.rename(path.with_suffix("." + uuid4().hex + ".bak"))
                    pair = p.image_pair(m, i)
                    if [p.sha(v) for v in pair] != inputs[i]["sha"]:
                        raise ValueError("Changed source")
                    (vec, extra, _), rows, blank = scene(
                        models, pair, inputs[i]["layout"], path, device
                    )
                    tmp = cache.with_suffix(".tmp")
                    tmp.write_text(
                        json.dumps(
                            dict(
                                protocol=token,
                                arm=k,
                                scene=i,
                                rgb=p.sha(path),
                                scores=[
                                    float(v) if np.isfinite(v) else None for v in vec
                                ],
                                extra=extra,
                                rows=[
                                    {
                                        h: (
                                            v
                                            if isinstance(v, str) or np.isfinite(v)
                                            else None
                                        )
                                        for h, v in row.items()
                                    }
                                    for row in rows
                                ],
                                blank=blank,
                            ),
                            default=float,
                            allow_nan=False,
                        ),
                        encoding="utf8",
                    )
                    tmp.replace(cache)
                r = p.read(cache)
                if (r["protocol"], r["arm"], r["scene"], r["rgb"]) != (
                    token,
                    k,
                    i,
                    p.sha(path),
                ):
                    raise ValueError("Invalid cache")
                results[k].append((r["scores"], r["extra"], ()))
                records.extend(
                    dict(
                        scene=i,
                        arm=k,
                        **{h: x if x is not None else np.nan for h, x in v.items()},
                    )
                    for v in r["rows"]
                )
                blanks[k + "_" + i] = r["blank"]
                print(k, j + 1, i, len(r["rows"]), flush=True)
            del models
        analyze(work, records)
        means = d.summarize(
            work,
            ids,
            results,
            [("R0", "R5")],
            diagnostic_fields=(),
            source_metrics=p.EXTRA,
        )
        p.write(work / "registry_metrics.json", means)
        manifest = work / "selected_split_manifest.json"
        p.write(
            manifest,
            dict(
                dataset="QXS-SAROPT",
                optical_dir=m["optical_dir"],
                sar_dir=m["sar_dir"],
                source_manifest_sha256=p.SPLIT_SHA,
                splits=dict(train=[], val=ids, test=[]),
            ),
        )
        artifacts = {
            f.relative_to(work).as_posix(): p.sha(f)
            for f in work.rglob("*")
            if f.is_file() and f.name != "run_metadata.json"
        }
        p.write(
            work / "run_metadata.json",
            dict(
                protocol=token,
                manifest_sha256=p.sha(manifest),
                checkpoint_hashes=HASHES,
                epoch=7,
                metric_profile="paper",
                output_policy=spec["output_policy"],
                device=spec["device"],
                artifacts=artifacts,
                blank_max=blanks,
                closure_max=max(r["closure"] for r in records),
                no_flat=[i for i in ids if not inputs[i]["layout"]["centers"]],
            ),
        )
        work.rename(out)
    if not smoke:
        register(out, token, spec)
    print("OK", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["check", "smoke", "all"])
    parser.add_argument("--device", choices=["cuda"], required=True)
    parser.add_argument("--metric-profile", choices=["paper"], required=True)
    run(parser.parse_args())
