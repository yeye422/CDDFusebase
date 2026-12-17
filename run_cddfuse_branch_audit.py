"""Frozen original CDDFuse E5: branch content, source ambiguity and readout."""

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import run_dgbf_mechanism as archive
from run_dgbf_mechanism import a, b, c, d, p, guard, base, train, old, save_once

OUT = Path("test_result/cddfuse_branch_audit_v1")
BRANCHES = ("base", "detail")
ARMS = ("normal",) + tuple(
    f"{branch}_{src}{suffix}"
    for branch in BRANCHES
    for src in ("opt", "sar")
    for suffix in ("", "_shift")
)
STEP = 0.05
SHIFT = 8


def protocol(device, smoke):
    _, _, m, _, ev = b.protocol(device)
    prior = p.read(c.OLD / "plan.json")
    meta = p.read(c.OLD / "run_metadata.json")
    root = b.ROOT / ev["training"][:12]
    path = d.ckpt(root, "B0", 5)
    ids = ev["cohorts"]["dev"]
    if (
        p.sha(c.OLD / "run_metadata.json") != old.META_SHA
        or a.digest(prior) != c.LOCK
        or meta["protocol"] != c.LOCK
        or prior["ev"] != ev
        or prior["ids"] != ids
        or len(set(ids)) != 64
        or p.sha(path) != prior["checkpoint_hashes"]["B0"]
    ):
        raise ValueError("Wrong C0+S0 reference")
    if smoke:
        ids = ids[:1]
    refs = {}
    for i in ids:
        inputs = [p.sha(f) for f in p.image_pair(m, i)]
        row, rgb = c.archived("C0", i, inputs, meta, prior)
        if p.sha(rgb) != row["rgb"] or len(row["scores"]) != 14:
            raise ValueError("Wrong original RGB or scores: " + i)
        refs[i] = row, rgb
    plan = dict(
        ids=ids,
        training=ev["training"],
        epoch=5,
        smoke=smoke,
        inputs={i: prior["inputs"][i] for i in ids},
        hashes=dict.fromkeys(ARMS, p.sha(path)),
        reused={"normal": (c.OLD / "B0").as_posix()},
        archive=old.META_SHA,
        checkpoint=path.as_posix(),
        evaluation=ev,
        step=STEP,
        shift_pixels=SHIFT,
        code={
            Path(f).name: p.sha(f)
            for f in (
                __file__,
                archive.__file__,
                old.__file__,
                c.__file__,
                base.b.__file__,
            )
        },
    )
    return m, plan, refs, root, path


def ratio(num, den):
    return float(num / den) if den > 1e-20 else None


def geometry(x, y):
    # x,y: channel x selected pixels. Statistics pool channels within one scene.
    u, v, w = (float(z.square().sum()) for z in (x, y, x - y))
    dots = (x * y).sum(0)
    dot = float(dots.sum())
    return dict(
        opt_rms=(u / x.numel()) ** 0.5,
        sar_rms=(v / y.numel()) ** 0.5,
        cosine=ratio(dot, (u * v) ** 0.5),
        diff_fraction=ratio(w, 2 * (u + v)),
        destructive=ratio(float((-2 * dots).clamp_min(0).sum()), u + v),
        opposing_pixels=float((dots < 0).double().mean()),
    )


def positional_gap(t, keep, valid):
    # Exclude wrap-around and invalid donor pixels from both comparisons.
    core = keep.clone()
    core[:, :SHIFT] = False
    core[:, SHIFT:] &= torch.as_tensor(
        valid[:, :-SHIFT], device=t.device, dtype=torch.bool
    )
    if int(core.sum()) < 32:
        return None

    def centered(z):
        z = z.double()
        return (z - z.mean(1, keepdim=True)).flatten()

    u = centered(t[0, :, core])
    v = centered(t[1, :, core])
    w = centered(t[1].roll(SHIFT, -1)[:, core])
    if min(float(z.norm()) for z in (u, v, w)) < 1e-10:
        return None
    return float(F.cosine_similarity(u, v, dim=0) - F.cosine_similarity(u, w, dim=0))


def feature_rows(features, ctx):
    valid, zones, _, flat = ctx
    masks = dict(
        valid=valid,
        flat=flat,
        **{k: zones[k] for k in ("shared", "opt_private", "sar_private")},
    )
    rows = []
    for branch, (x, y) in features.items():
        pair = torch.cat((x, y))
        low = F.avg_pool2d(pair, 5, 1, 2, count_include_pad=False)
        for name, mask in masks.items():
            keep = torch.as_tensor(mask, device=x.device, dtype=torch.bool)
            n = int(keep.sum())
            if n < 32:
                continue
            for band, t in (("raw", pair), ("low", low), ("high", pair - low)):
                u, v = t[:, :, keep].double().unbind()
                if band == "low":
                    u = u - u.mean(1, keepdim=True)
                    v = v - v.mean(1, keepdim=True)
                rows.append(
                    dict(
                        branch=branch,
                        zone=name,
                        band=band,
                        pixels=n,
                        position_gap=positional_gap(t, keep, valid),
                        **geometry(u, v),
                    )
                )
    return rows


def separation(u, v):
    # Matched perturbation delivered to opposite sources: [u,0] versus [0,v].
    # Projection onto the retained orthonormal sum subspace gives (u-v)/sqrt(2).
    return ratio(
        float((u - v).square().sum()), 2 * float(u.square().sum() + v.square().sum())
    )


def routes(models, features, fused, o, x, ref, baseline, s):
    info, private = a.layout(s[0], s[1])
    if info != ref["layout"]:
        raise ValueError("Probe regions changed")
    probes = base.b.perturb(x, a.probes(s[1], info, private))
    rows = []
    enc = models["encoder"]

    def decode(bb, dd):
        return a.array(models["decoder"](o, bb, dd)[0])

    f0 = a.array(baseline)
    for tag, sp, dx, roi in probes:
        op = o + (sp - x)
        if bool(((op < 0) | (op > 1)).any()):
            raise ValueError("Clipped optical probe")
        np.testing.assert_allclose(a.array(op - o), dx, rtol=0, atol=1e-7)
        bp, dp = enc(sp)[:2]
        bq, dq = enc(op)[:2]
        bo, bs = features["base"]
        do, ds = features["detail"]
        sep_b = separation(bq - bo, bp - bs)
        sep_d = separation(dq - do, dp - ds)
        bb = models["base_fuse"](bo + bp)
        dd = models["detail_fuse"](do + dp)
        cb, cd, inter, total, err = a.effects(
            f0, decode(bb, fused[1]), decode(fused[0], dd), decode(bb, dd)
        )
        # Hold the optical skip fixed to isolate optical encoder routes too.
        bb = models["base_fuse"](bq + bs)
        dd = models["detail_fuse"](dq + ds)
        ob, od, oi, ot, oe = a.effects(
            f0, decode(bb, fused[1]), decode(fused[0], dd), decode(bb, dd)
        )
        full_opt = a.array(models["decoder"](op, bb, dd)[0]) - f0
        row = dict(
            **tag,
            base_source_retained=sep_b,
            detail_source_retained=sep_d,
            closure=max(err, oe),
        )
        for key, value in (
            ("base", cb),
            ("detail", cd),
            ("interaction", inter),
            ("total", total),
            ("opt_base", ob),
            ("opt_detail", od),
            ("opt_interaction", oi),
            ("opt_encoded", ot),
            ("opt_skip_given_encoded", full_opt - ot),
            ("opt_total", full_opt),
        ):
            delta = a.array(op - o) if key.startswith("opt_") else dx
            for metric, num in old.effects(value, delta, roi).items():
                row[key + "_" + metric] = num
        rows.append(row)
    if len(rows) != len(ref["trials"]):
        raise ValueError("Missing probes")
    for r, t in zip(rows, ref["trials"]):
        for key in ("kind", "seed", "scale", "sign"):
            if r[key] != t[key]:
                raise ValueError("Unmatched probe " + key)
        for key in ("gain", "proj", "outside"):
            np.testing.assert_allclose(r["total_" + key], t[key], rtol=1e-4, atol=1e-6)
    return rows


def variants(features):
    for branch, (u, v) in features.items():
        diff = STEP * (u - v)
        for src, sign in (("opt", 1), ("sar", -1)):
            name = branch + "_" + src
            yield name, branch, (u + v) + sign * diff
            yield name + "_shift", branch, (u + v) + sign * diff.roll(SHIFT, -1)


@torch.inference_mode()
def scene(models, pair, ref, folder, device):
    _, s, col, (o, x) = d.source_pair(pair, device)
    ctx = base.audit.source_masks(col[:, :, 0], s)
    bo, do, bs, ds = train.encode_source_pair(models["encoder"], o, x)
    features = dict(base=(bo, bs), detail=(do, ds))
    fused = [models[k + "_fuse"](u + v) for k, (u, v) in features.items()]
    y = models["decoder"](o, *fused)[0]
    rgb, _ = a.compose_rgb_y(d.quantize(y), col)
    if hashlib.sha256(cv2.imencode(".png", rgb)[1].tobytes()).hexdigest() != ref["rgb"]:
        raise ValueError("Original RGB replay differs")
    stats = feature_rows(features, ctx)
    probes = routes(models, features, fused, o, x, ref, y, (col[:, :, 0], s))
    records = {}
    for name, k, value in variants(features):
        inputs = fused.copy()
        inputs[BRANCHES.index(k)] = models[k + "_fuse"](value)
        alt = models["decoder"](o, *inputs)[0]
        guard.check_tensor_list(dict(y=alt), "intervention")
        result = guard.pilot.score(
            folder / (name + ".png"), alt, col, pair, (col[:, :, 0], s, ctx), device
        )
        records[name] = dict(result, mae_dn=float((alt - y).abs().mean() * 255))
    return dict(features=stats, probes=probes, records=records)


def aggregate(work, table, rows, keys, metrics):
    # Equal weight per scene, regardless of the number of seeds or polarities.
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in (*keys, "scene"))].append(row)
    by_scene = []
    pooled = defaultdict(list)
    for group, items in groups.items():
        record = dict(zip((*keys, "scene"), group))
        for n in metrics:
            values = [r[n] for r in items if r[n] is not None]
            if len(values) != len(items):
                record[n] = None
                continue
            value = float(np.mean(values))
            if not np.isfinite(value):
                raise ValueError(n)
            record[n] = value
            pooled[group[:-1], n].append(value)
        by_scene.append(record)
    a.table(work / (table + "_scene.csv"), by_scene)
    summary = []
    for (group, n), items in pooled.items():
        x = np.asarray(items)
        lo, hi = (None, None)
        if len(x) > 1:
            idx = np.random.default_rng(42).integers(len(x), size=(2000, len(x)))
            lo, hi = np.quantile(x[idx].mean(1), [0.025, 0.975])
        summary.append(
            dict(
                **dict(zip(keys, group)),
                metric=n,
                n=len(x),
                mean=x.mean(),
                ci_low=lo,
                ci_high=hi,
            )
        )
    a.table(work / (table + "_summary.csv"), summary)


def evaluate(models, m, plan, refs, out, device):
    work = out.with_name("." + out.name + "-pending")
    save_once(work / "plan.json", plan)
    token = a.digest(plan)
    records = {}
    features, probes, changes = [], [], []
    for j, i in enumerate(plan["ids"], 1):
        ref, rgb = refs[i]
        records["normal", i] = ref
        archive.export_rgb(work, "normal", i, ref, rgb)
        folder = work / "cache" / i
        if not folder.exists():
            tmp = p.stage_dir(folder)
            pair = p.image_pair(m, i)
            if [p.sha(x) for x in pair] != plan["inputs"][i]:
                raise ValueError("Source changed")
            result = scene(models, pair, ref, tmp, device)
            p.write(tmp / "record.json", dict(scene=i, token=token, **result))
            (tmp / "sha256").write_text(p.sha(tmp / "record.json"), encoding="ascii")
            tmp.rename(folder)
        if (folder / "sha256").read_text(encoding="ascii") != p.sha(
            folder / "record.json"
        ):
            raise ValueError("Changed cached record")
        saved = p.read(folder / "record.json")
        if saved["token"] != token or saved["scene"] != i:
            raise ValueError("Cache mismatch")
        for arm in ARMS[1:]:
            row = saved["records"][arm]
            archive.export_rgb(work, arm, i, row, folder / (arm + ".png"))
            records[arm, i] = row
            changes.append(dict(scene=i, arm=arm, mae_dn=row["mae_dn"]))
        features.extend(dict(scene=i, **r) for r in saved["features"])
        probes.extend(dict(scene=i, **r) for r in saved["probes"])
        print(j, len(plan["ids"]), i, flush=True)
    a.table(work / "changes.csv", changes)
    a.table(work / "probes.csv", probes)
    aggregate(
        work, "features", features, ("branch", "zone", "band"), list(features[0])[4:]
    )
    aggregate(work, "routes", probes, ("kind", "scale"), list(probes[0])[5:])
    pairs = [("normal", k) for k in ARMS[1:]] + [
        (k + "_shift", k) for k in ARMS[1:] if not k.endswith("_shift")
    ]
    archive.summarize(
        work, plan["ids"], ARMS, records, pairs, "原版 C0+S0 E5 分支与相加诊断"
    )
    archive.publish(work, out, m, plan, device)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=("check", "smoke", "evaluate"))
    cli.add_argument("--device", choices=["cuda"], required=True)
    cli.add_argument("--metric-profile", choices=["paper"], required=True)
    args = cli.parse_args()
    guard.configure()
    device = d.cuda_device(args.device)
    m, plan, refs, root, path = protocol(device, args.mode == "smoke")
    out = (
        Path("tmp") / ("branch_audit_" + uuid4().hex[:10])
        if plan["smoke"]
        else OUT / (a.digest(plan)[:12] + "_dev64")
    )
    print(path, device, len(plan["ids"]), out, flush=True)
    if not out.exists() or args.mode == "check":
        state = b.load(root, "B0", 5, plan["training"])
        if (
            state["history"][0]["optimizer_steps"] != 128
            or state["history"][0]["skipped"] != 0
        ):
            raise ValueError("Incomplete E5")
        models = train.build_models(device, "old_baseline")
        train.load_model_weights(models, state)
        for module in models.values():
            module.eval().requires_grad_(False)
        if args.mode == "check":
            print("Verified original E5, manifest and reference RGB.")
            return
        evaluate(models, m, plan, refs, out, device)
    archive.register(out, plan, dict.fromkeys(ARMS, path), "BRANCH-AUDIT")


if __name__ == "__main__":
    main()
