"""P5-B: frozen source substitution before the SAR Base/Detail split."""

import argparse
from pathlib import Path
from uuid import uuid4
import hashlib
import shutil
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import run_cddfuse_paths_p5a as a
import audit_cddfuse_sources as audit

p, d, exp = a.p, a.d, a.exp
ROOT = Path("test_result/cddfuse_base_p5b_v1")
PARENT = "acbf66b8ebc4743604537ff183909b076a92286926b30414b62cb843d1466761"
OLD = a.ROOT / PARENT[:12]
GRID = (0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.3, 1.7, 2.2)
ARMS = ("A0", "A1", "A2", "A3", "A4", "A5", "A1c")
PAIRS = [("A0", k) for k in ARMS[1:]] + [
    ("A2", "A1"),
    ("A3", "A1"),
    ("A1c", "A4"),
    ("A1", "A5"),
    ("A4", "A5"),
]
PROBES = ("grain", "point", "line", "private")


def context(s):
    """Opposite pairs at radius 2. The predictor has no access to the central 3x3."""
    h, w = s.shape[-2:]
    pad = F.pad(s, (2,) * 4, mode="replicate")

    def at(i, j):
        return pad[..., 2 + i : 2 + i + h, 2 + j : 2 + j + w]

    directions = [(2, j) for j in range(-2, 3)] + [(i, 2) for i in range(-1, 2)]
    l, r = [torch.cat([at(k * i, k * j) for i, j in directions], 1) for k in (1, -1)]
    valid = (l > 0) & (r > 0)
    weight = valid.float() / (1 + ((l - r) / 0.12).square())
    mass = weight.sum(1, keepdim=True)
    weight = weight / mass.clamp_min(1e-8)
    mid = (l + r) * 0.5
    mu = (mid * weight).sum(1, keepdim=True)
    scale = (weight * ((mid - mu).abs() + 0.5 * (l - r).abs())).sum(
        1, keepdim=True
    ) + 0.025
    diff = s - mu
    # A pair agreeing with the center supports a thin line. Large residuals
    # without pair support receive only a bounded fraction of their contrast.
    support = (
        valid.float() * torch.exp(-((l - s).abs() + (r - s).abs()) / (scale + 0.02))
    ).amax(1, keepdim=True)
    peak = torch.sigmoid((diff.abs() / scale - 2.5) * 3)
    gate = 0.65 * support + 0.25 * peak
    restored = mu + gate * diff.clamp(-3 * scale, 3 * scale)
    # Only preserve NoData and boundary pixels where no opposite pair is available.
    mask = (s > 0) & (mass > 0)
    mask[..., :2, :] = mask[..., -2:, :] = False
    mask[..., :, :2] = mask[..., :, -2:] = False
    return torch.where(mask, mu, s), torch.where(mask, restored, s)


def gaussian(s, sigma):
    v = torch.arange(-4, 5, device=s.device, dtype=s.dtype)
    k = torch.softmax(-v.square() / (2 * sigma**2), dim=0)
    kernel = torch.outer(k, k)[None, None]

    def blur(x):
        return F.conv2d(F.pad(x, (4,) * 4, mode="replicate"), kernel)

    return torch.where(s > 0, blur(s) / blur((s > 0).float()).clamp_min(1e-8), s)


def renderer(models, o):
    enc = models["encoder"]
    bo, do, _ = enc(o)

    def render(s, sigmas, cal=False):
        def base(x):
            return models["base_fuse"](bo + x)

        def detail(x):
            return models["detail_fuse"](do + x)

        def dec(b, h):
            return a.array(models["decoder"](o, b, h)[0])

        b, h, _ = enc(s)
        b, h = base(b), detail(h)
        out = {}
        if not cal:
            out["A0"] = dec(b, h)
        for key, x in zip(("A4", "A5"), context(s)):
            out[key] = dec(base(enc(x)[0]), h)
        for i, sigma in enumerate(sigmas):
            if i and sigma == sigmas[0]:
                out["A1c"] = out["A1"]
                continue
            bg, hg, _ = enc(gaussian(s, sigma))
            bg = base(bg)
            if cal:
                out[str(sigma)] = dec(bg, h)
            elif i == 0:
                hg = detail(hg)
                out.update(A1=dec(bg, h), A2=dec(b, hg), A3=dec(bg, hg))
            else:
                out["A1c"] = dec(bg, h)
        return out

    return render


def inputs(m, i, spec, device):
    pair = p.image_pair(m, i)
    info = spec["inputs"][i]
    if [p.sha(x) for x in pair] != info["sha"]:
        raise ValueError("Source changed " + i)
    _, s, col, (o, x) = d.source_pair(pair, device)
    layout, private = a.layout(col[:, :, 0], s)
    if layout != info["layout"]:
        raise ValueError("ROI changed " + i)
    return pair, s, col, o, x, list(a.probes(s, layout, private))


def perturb(x, probes, cal=False):
    for kind, seed, delta, mask in probes:
        if cal and kind != "grain":
            continue
        for scale in (1.0,) if cal else (1.0, 0.5):
            for sign in (1, -1):
                sp = (
                    x
                    + torch.tensor(
                        delta * scale * sign / 255, device=x.device, dtype=x.dtype
                    )[None, None]
                )
                if bool(((sp < 0) | (sp > 1)).any()):
                    raise ValueError("Clipping")
                yield dict(kind=kind, seed=seed, scale=scale, sign=sign), sp, a.array(
                    sp - x
                ), mask


def pick(rows):
    avg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "scene"}
    if not np.isfinite(list(avg.values())).all():
        raise ValueError("Calibration failed")

    def match(target):
        # First crossing avoids the strong-blur branch of a nonmonotone curve.
        for lo, hi in zip(GRID, GRID[1:]):
            left, right = avg[str(lo)], avg[str(hi)]
            if left != right and min(left, right) <= target <= max(left, right):
                return round(lo + (target - left) * (hi - lo) / (right - left), 6)
        return min(GRID, key=lambda g: abs(avg[str(g)] - target))

    return dict(gain=avg, sigmas=[match(avg[t]) for t in ("A5", "A4")])


def calibrate(models, m, spec, device):
    rows = []
    for i in spec["cal"]:
        _, _, _, o, x, probes = inputs(m, i, spec, device)
        run = renderer(models, o)
        ref = run(x, GRID, True)
        gains = []
        for _, sp, dx, _ in perturb(x, probes, True):
            y = run(sp, GRID, True)
            gains.append(
                {
                    k: np.sqrt(((v - ref[k]) ** 2).sum() / (dx**2).sum())
                    for k, v in y.items()
                }
            )
        if len(gains) != 6:
            raise ValueError("Incomplete calibration")
        rows.append(
            dict(scene=i, **{k: float(np.mean([g[k] for g in gains])) for k in ref})
        )
        print("cal", i, flush=True)
    return dict(rows=rows, **pick(rows))


def clean(values):
    return [float(v) if v is not None and np.isfinite(v) else None for v in values]


def evaluate_scene(work, models, m, spec, k, i, sigmas, device):
    pair, s, col, o, x, probes = inputs(m, i, spec, device)
    run = renderer(models, o)
    ref = run(x, sigmas)
    direct = a.forward_variant(models, "original", o, x)[0]
    np.testing.assert_allclose(a.array(direct), ref["A0"], rtol=0, atol=1e-6)
    np.testing.assert_allclose(
        a.array(a.forward_variant(models, "original", o, gaussian(x, sigmas[0]))[0]),
        ref["A3"],
        rtol=0,
        atol=1e-6,
    )
    prior = None
    if not spec["smoke"]:
        prior = p.read(OLD / k / (i + ".json"))
        if (prior["protocol"], prior["arm"], prior["scene"]) != (PARENT, k, i):
            raise ValueError("Wrong archive")
    ctx = audit.source_masks(col[:, :, 0], s)
    data = {}
    for arm in ARMS:
        path = work / (arm + ".png")
        bgr, y = a.compose_rgb_y(
            np.rint(ref[arm].astype(np.float32).clip(0, 1) * 255).astype(np.uint8), col
        )
        if arm == "A0" and prior:
            shutil.copyfile(OLD / k / "rgb" / (i + ".png"), path)
            if p.sha(path) != prior["rgb"]:
                raise ValueError("Archived RGB changed")
            np.testing.assert_array_equal(cv2.imread(str(path)), bgr)
            scores = prior["scores"]
        else:
            p.atomic_rgb(path, cv2.imencode(".png", bgr)[1].tobytes())
            scores = clean(
                p.score_one(path, pair, hashlib.sha256(y.tobytes()).hexdigest())[0]
            )
        saved = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2YCrCb)[:, :, 0]
        raw = dict(zip(d.METRICS, scores))
        source = audit.diagnose(col[:, :, 0], s, saved, ctx, raw, device)
        extra = {name: v for name, v in source.items() if name not in raw}
        data[arm] = dict(
            rgb=p.sha(path),
            scores=scores,
            source=dict(zip(extra, clean(extra.values()))),
        )
    trials = []
    for j, (info, sp, dx, mask) in enumerate(perturb(x, probes)):
        out = run(sp, sigmas)
        energy = (dx**2).sum()
        for arm in ARMS:
            diff = out[arm] - ref[arm]
            vals = dict(
                proj=float((diff * dx).sum() / energy),
                gain=float(np.sqrt((diff**2).sum() / energy)),
                outside=float(np.sqrt((diff[~mask] ** 2).sum() / energy)),
            )
            if arm == "A0" and prior:
                old = prior["rows"][j]
                if any(old[t] != v for t, v in info.items()):
                    raise ValueError("Probe mismatch")
                np.testing.assert_allclose(
                    list(vals.values()),
                    [old["sar_" + t] for t in vals],
                    atol=2e-5,
                    rtol=0,
                )
                vals = {t: old["sar_" + t] for t in vals}
            trials.append(dict(scene=i, arm=arm, **info, **vals))
    if len(trials) != 28 * len(ARMS):
        raise ValueError("Incomplete trials")
    return dict(data=data, trials=trials)


def summarize(work, ids, cache):
    samples = {arm: [] for arm in ARMS}
    trials = []
    for i in ids:
        record = cache[i]
        trials.extend(record["trials"])
        for arm, v in record["data"].items():
            names = tuple(v["source"])
            samples[arm].append((v["scores"], list(v["source"].values()), ()))
    scores = d.summarize(
        work, ids, samples, PAIRS, diagnostic_fields=(), source_metrics=names
    )
    p.write(work / "registry_metrics.json", scores)
    a.table(work / "trials.csv", trials)
    groups = a.defaultdict(list)
    for r in trials:
        groups[r["scene"], r["arm"], r["kind"], r["scale"]].append(r)
    per = {
        key: {t: np.mean([r[t] for r in rs]) for t in ("proj", "gain", "outside")}
        for key, rs in groups.items()
    }
    for (i, arm, kind, scale), v in per.items():
        den = per[i, arm, "grain", scale]["gain"]
        v["selectivity"] = v["proj"] / den if den > 1e-6 else np.nan
    a.table(
        work / "by_scene.csv",
        [
            dict(scene=i, arm=arm, kind=t, scale=scale, **v)
            for (i, arm, t, scale), v in per.items()
        ],
    )
    rows = []
    for scale in (1.0, 0.5):
        for kind in PROBES:
            for metric in ("proj", "gain", "outside", "selectivity"):
                x = np.array(
                    [[per[i, k, kind, scale][metric] for k in ARMS] for i in ids]
                )
                x = x[np.isfinite(x).all(axis=1)]
                n = len(x)
                for u, v in PAIRS:
                    left, right = x[:, ARMS.index(u)], x[:, ARMS.index(v)]
                    delta = right - left
                    lo, hi = (
                        np.quantile(
                            delta[
                                np.random.default_rng(a.SEED).integers(
                                    n, size=(2000, n)
                                )
                            ].mean(1),
                            [0.025, 0.975],
                        )
                        if n > 1
                        else (None, None)
                    )
                    rows.append(
                        dict(
                            kind=kind,
                            scale=scale,
                            metric=metric,
                            control=u,
                            candidate=v,
                            n=n,
                            before=left.mean() if n else None,
                            after=right.mean() if n else None,
                            delta=delta.mean() if n else None,
                            ci_low=lo,
                            ci_high=hi,
                            increases=int((delta > 0).sum()),
                        )
                    )
    a.table(work / "path_summary.csv", rows)
    matches = []
    for r in rows:
        if (
            r["kind"] == "grain"
            and r["metric"] == "gain"
            and (r["control"], r["candidate"]) in (("A1c", "A4"), ("A1", "A5"))
        ):
            gap = abs(r["after"] - r["before"]) / max(r["before"], 1e-8)
            matches.append(
                dict(**r, relative_gap=gap, matched=bool(gap <= 0.05 and r["n"] >= 48))
            )
    a.table(work / "matching.csv", matches)


def protocol(smoke, device):
    m, base = a.protocol(False)
    old = p.read(OLD / "plan.json")
    meta = p.read(OLD / "run_metadata.json")
    if (
        a.digest(old) != PARENT
        or meta["protocol"] != PARENT
        or any(base[key] != old[key] for key in base)
    ):
        raise ValueError("P5-A plan or code mismatch")
    if (old["device"], old["numpy"], old["opencv"]) != (
        d.device_identity(device),
        np.__version__,
        cv2.__version__,
    ):
        raise ValueError("Use P5-A runtime")
    for k, h in a.HASHES.items():
        if p.sha(d.ckpt(exp.ROOT, k, 7)) != h:
            raise ValueError("Wrong weights")
    ids = old["ids"]
    cal, screen = ids[:8], ids[8:]
    if len(set(ids)) != 64 or set(cal) & set(screen):
        raise ValueError("Split mismatch")
    inputs = old["inputs"]
    if smoke:
        screen = cal = ["4666"]
        pair = p.image_pair(m, screen[0])
        inputs = {
            "4666": dict(
                layout=a.layout(*p.sources(*pair))[0], sha=[p.sha(f) for f in pair]
            )
        }
    return m, dict(
        parent=PARENT,
        metadata=p.sha(OLD / "run_metadata.json"),
        cal=cal,
        ids=screen,
        inputs=inputs,
        smoke=smoke,
        code=p.sha(Path(__file__)),
        audit=p.sha(Path(audit.__file__)),
        grid=list(GRID),
        device=old["device"],
        checkpoint_hashes=a.HASHES,
        source_manifest=p.SPLIT_SHA,
        metric_profile="paper",
        output_policy=old["output_policy"],
    )


def entries(out, spec, token, k):
    manifest = out / "selected_split_manifest.json"
    meta = p.read(out / "run_metadata.json")
    scores = out / "registry_metrics.json"
    if (
        meta["protocol"] != token
        or meta["arm"] != k
        or p.read(manifest)["splits"]["val"] != spec["ids"]
    ):
        raise ValueError("Invalid group")
    for name, h in meta["artifacts"].items():
        if p.sha(out / name) != h:
            raise ValueError("Modified " + name)
    group = f"QXS-P5B-E7-{token[:12]}-{k}"
    return [
        dict(
            id=group + "-" + arm,
            comparable_group=group,
            task="diagnostic",
            status="validation_complete",
            method=f"P5B {k} {arm}",
            dataset="QXS-SAROPT",
            split="val",
            offset=0,
            sample_count=len(spec["ids"]),
            split_manifest=manifest.as_posix(),
            split_manifest_sha256=p.sha(manifest),
            checkpoint=d.ckpt(exp.ROOT, k, 7).as_posix(),
            checkpoint_sha256=a.HASHES[k],
            result_dir=(out / arm).as_posix(),
            raw_metrics=(out / arm / "metrics.csv").as_posix(),
            metadata_path=(out / "run_metadata.json").as_posix(),
            metrics=values,
            metric_profile="paper",
            output_policy=spec["output_policy"],
            metric_source=dict(
                type="json_paths",
                path=scores.as_posix(),
                paths={h: [arm, h] for h in values},
            ),
        )
        for arm, values in p.read(scores).items()
    ]


@torch.inference_mode()
def execute(out, spec, token, k, m, device):
    if out.exists():
        return
    work = out.with_name("." + k + "-pending")
    work.mkdir(parents=True, exist_ok=True)
    plan = work / "plan.json"
    if plan.exists() and a.digest(p.read(plan)) != token:
        raise ValueError("Wrong pending plan")
    if not plan.exists():
        p.write(plan, spec)
    models = d.train.build_models(device, "old_baseline")
    d.train.load_model_weights(models, exp.check_checkpoint(k, 7, a.HASHES[k]))
    for model in models.values():
        model.eval().requires_grad_(False)
    lock = work / "calibration.json"
    if not lock.exists():
        tmp = lock.with_suffix(".tmp")
        p.write(tmp, calibrate(models, m, spec, device))
        tmp.replace(lock)
    cal = p.read(lock)
    if [r["scene"] for r in cal["rows"]] != spec["cal"] or pick(cal["rows"])[
        "sigmas"
    ] != cal["sigmas"]:
        raise ValueError("Calibration mismatch")
    print(k, "sigma A1/A1c", cal["sigmas"], flush=True)
    cache = {}
    for arm in ARMS:
        (work / arm / "rgb").mkdir(parents=True, exist_ok=True)
    for j, i in enumerate(spec["ids"]):
        scene = work / "cache" / i
        if not scene.exists():
            tmp = p.stage_dir(scene)
            if not spec["smoke"]:
                key = f"{k}/{i}.json"
                if (
                    p.sha(OLD / key)
                    != p.read(OLD / "run_metadata.json")["artifacts"][key]
                ):
                    raise ValueError("P5-A cache changed")
            record = evaluate_scene(tmp, models, m, spec, k, i, cal["sigmas"], device)
            p.write(
                tmp / "record.json",
                dict(protocol=token, arm=k, scene=i, calibration=p.sha(lock), **record),
            )
            tmp.rename(scene)
        r = p.read(scene / "record.json")
        if (r["protocol"], r["arm"], r["scene"], r["calibration"]) != (
            token,
            k,
            i,
            p.sha(lock),
        ):
            raise ValueError("Cache mismatch")
        for arm in ARMS:
            dest = work / arm / "rgb" / (i + ".png")
            if not dest.exists():
                part = dest.with_suffix(".part")
                shutil.copyfile(scene / (arm + ".png"), part)
                part.replace(dest)
            if p.sha(dest) != r["data"][arm]["rgb"]:
                raise ValueError("RGB mismatch")
        cache[i] = r
        print(k, j + 1, "/", len(spec["ids"]), i, flush=True)
    summarize(work, spec["ids"], cache)
    manifest = work / "selected_split_manifest.json"
    p.write(
        manifest,
        dict(
            dataset="QXS-SAROPT",
            optical_dir=m["optical_dir"],
            sar_dir=m["sar_dir"],
            source_manifest_sha256=p.SPLIT_SHA,
            splits=dict(train=[], val=spec["ids"], test=[]),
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
            arm=k,
            epoch=7,
            checkpoint_sha256=a.HASHES[k],
            device=spec["device"],
            metric_profile="paper",
            output_policy=spec["output_policy"],
            manifest_sha256=p.sha(manifest),
            artifacts=artifacts,
        ),
    )
    work.rename(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["check", "smoke", "all"])
    parser.add_argument("--device", choices=["cuda"], required=True)
    parser.add_argument("--metric-profile", choices=["paper"], required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = d.cuda_device(args.device)
    smoke = args.mode == "smoke"
    m, spec = protocol(smoke, device)
    token = a.digest(spec)
    out = ROOT / ("smoke_" + uuid4().hex if smoke else token[:12])
    print(out, "cal", len(spec["cal"]), "screen", len(spec["ids"]), flush=True)
    if args.mode == "check":
        return
    for k in ("R5", "R0"):
        execute(out / k, spec, token, k, m, device)
        if not smoke:
            d.register_many(entries(out / k, spec, token, k))
    print("OK", out)


if __name__ == "__main__":
    main()
