"""Matched original E4 -> E5 DGBF pilot. No baseline training or dev inference."""

import argparse
from copy import copy
import hashlib
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import torch

import cddfuse_dgbf as net
import run_cddfuse_p6d1b as b
import run_cddfuse_p6d1c as c
from run_cddfuse_p6d1b import a, d, p, guard, base, train, save_once, selected

ROOT = Path("models/cddfuse_dgbf_v1")
OUT = Path("test_result/cddfuse_dgbf_v1")
ARMS = ("C0", *net.ARMS)
KEYS = dict(b.KEYS, selector="DGBF")
META_SHA = "624be02d5bf5e172ea3ba0400ab9180d580f8f0bc4a69984496221b0e0cf52cb"


def protocol(device):
    args, pairs, m, orig, ev = b.protocol(device)
    prior = p.read(c.OLD / "plan.json")
    meta = p.read(c.OLD / "run_metadata.json")
    old = b.ROOT / ev["training"][:12]
    ref = d.ckpt(old, "B0", 5)
    ids = ev["cohorts"]["dev"]
    if (
        p.sha(c.OLD / "run_metadata.json") != META_SHA
        or a.digest(prior) != c.LOCK
        or meta["protocol"] != c.LOCK
        or prior["ev"] != ev
        or prior["ids"] != ids
        or len(ids) != 64
        or p.sha(ref) != prior["checkpoint_hashes"]["B0"]
        or p.read(old / "protocol.json") != orig
        or p.read(old / "train_split.json") != selected(m, "train", orig["train_ids"])
        or p.read(c.OLD / "selected_split_manifest.json") != selected(m, "val", ids)
    ):
        raise ValueError("Cannot reuse P6-D1-B B0 E5 protocol")
    row = b.load(old, "B0", 5, ev["training"])["history"][0]
    spec = dict(
        parent=ev["training"],
        init=orig["init"],
        init_sha=orig["init_sha"],
        recipe=orig["recipe"],
        train_ids=orig["train_ids"],
        device=orig["device"],
        fingerprints=[row["sample_order"], row["augmented_sha"]],
        reference=ref.as_posix(),
        reference_sha=p.sha(ref),
        archive=c.LOCK,
        arms=list(net.ARMS),
        loss="B0 S0 + 2*decomposition",
        code={Path(x).name: p.sha(x) for x in (__file__, net.__file__, c.__file__)},
    )
    c.check_order(row, spec)
    for i in ids:
        data, src = c.archived(
            "C0", i, [p.sha(f) for f in p.image_pair(m, i)], meta, prior
        )
        if p.sha(src) != data["rgb"] or len(data["scores"]) != 14:
            raise ValueError("Invalid archived scores or RGB " + i)
    return args, pairs, m, spec, ev


def selector(arm, device):
    # Keep loader/augmentation RNG identical to B0 after creating the new layers.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model = net.DGBF(arm)
    return model.to(device)


def setup(arm, args, device, gen):
    models, opts, sched = b.setup(device, args, d.phase1_state(), gen)
    models["selector"] = selector(arm, device)
    extra = train.make_optimizers({"selector": models["selector"]}, args)
    opts.update(extra)
    sched.update(train.make_schedulers(extra, args))
    if (
        opts["selector"].state
        or opts["selector"].param_groups[0]["lr"]
        != opts["base_fuse"].param_groups[0]["lr"]
    ):
        raise ValueError("Wrong initial selector optimizer")
    return models, opts, sched


def decode(models, o, merged, do, ds):
    return models["decoder"](
        o, models["base_fuse"](merged), models["detail_fuse"](do + ds)
    )[0]


def forward(models, arm, o, s, mask, loss, probe=False):
    if arm != models["selector"].arm:
        raise ValueError("Wrong selector")
    bo, do, bs, ds = train.encode_source_pair(models["encoder"], o, s)
    merged, w = models["selector"](bo, do, bs, ds)
    y = decode(models, o, merged, do, ds)
    fusion, stats, grads = b.components("B0", o, s, y, mask, loss)
    decomp = guard.stable_cc(do, ds).square() / (1.01 + guard.stable_cc(bo, bs))
    with torch.no_grad():
        stats.update(
            optical_weight=w[:, 0].mean(),
            weight_deviation=(w[:, 0] - 0.5).abs().mean(),
            merged_mae=(merged - (bo + bs)).abs().mean(),
        )
    if probe:
        params = tuple(w for model in models.values() for w in model.parameters())
        for label, g in grads.items():
            values = torch.autograd.grad(y, params, g, retain_graph=True)
            start = 0
            for key, model in models.items():
                stop = start + len(list(model.parameters()))
                stats[key + "_" + label.lower()] = (
                    torch.stack([v.square().sum() for v in values[start:stop]])
                    .sum()
                    .sqrt()
                )
                start = stop
    return fusion + 2 * decomp, dict(stats, decomp=decomp, fusion=fusion)


def load(root, spec, arm):
    if arm not in net.ARMS:
        raise ValueError(arm)
    with patch.object(b, "KEYS", KEYS):
        state = b.load(root, arm, 5, a.digest(spec))
    c.check_order(state["history"][0], spec)
    model = selector(arm, "cpu")
    model.load_state_dict(state["DGBF"])
    guard.check_tensor_list(state["DGBF"], "selector checkpoint")
    opt = state["optimizers"]["selector"]["state"]
    if len(opt) != len(state["DGBF"]) or any(
        not bool(v["exp_avg_sq"].any()) for v in opt.values()
    ):
        raise ValueError("Inactive selector layer")
    return state


def entry(group, arm, *args):
    row = b.entry("QXS-DGBF-" + group, arm, *args)
    row["method"] = "DGBF " + arm if arm != "C0" else "CDDFuse C0 (P6-D1-B B0)"
    return row


def fit(root, spec, recipe, pairs, m, device, arm):
    if arm not in net.ARMS:
        raise ValueError("No baseline training")
    token = a.digest(spec)
    path = d.ckpt(root, arm, 5)
    manifest = root / "train_split.json"
    save_once(root / "protocol.json", spec)
    save_once(manifest, selected(m, "train", spec["train_ids"]))
    if not path.exists():
        args = copy(recipe)
        args.output_dir = root
        args.run_name = arm
        train.seed_everything(42)
        loader, gen = d.make_loader(pairs, args)
        models, opts, sched = setup(arm, args, device, gen)
        # Use the archived single-process epoch unchanged, including clipping by module.
        with patch.object(b, "forward", forward), patch.object(guard, "KEYS", KEYS):
            row = b.epoch(models, opts, args, device, loader, path.parent, 5)
        c.check_order(row, spec)
        for k in opts:
            sched[k].step()
            for group in opts[k].param_groups:
                group["lr"] = max(group["lr"], args.min_lr)
        d.snapshot(
            path,
            dict(
                token=token,
                arm=arm,
                epoch=4,
                args=vars(args),
                rng=d.capture(gen),
                history=[row],
                **{v: models[k].state_dict() for k, v in KEYS.items()},
                optimizers={k: v.state_dict() for k, v in opts.items()},
                schedulers={k: v.state_dict() for k, v in sched.items()},
            ),
        )
    state = load(root, spec, arm)
    raw = path.parent / "history_e5.json"
    save_once(raw, state["history"])
    d.register_many(
        [
            entry(
                token[:12] + "-TRAIN-E5",
                arm,
                "train",
                path,
                manifest,
                path.parent,
                root / "protocol.json",
                raw,
                len(pairs),
            )
        ]
    )
    print("Verified", arm, path, flush=True)


def effects(diff, dx, roi):
    energy = (dx**2).sum()
    if energy <= 0 or not np.isfinite(diff).all():
        raise FloatingPointError("Invalid response")
    return dict(
        proj=float((diff * dx).sum() / energy),
        gain=float(np.sqrt((diff**2).sum() / energy)),
        outside=float(np.sqrt((diff[~roi] ** 2).sum() / energy)),
    )


@torch.inference_mode()
def measure(models, arm, pair, path, device, smoke):
    _, s, col, (o, x) = d.source_pair(pair, device)
    enc = models["encoder"]
    sel = models["selector"]
    bo, do, bs, ds = train.encode_source_pair(enc, o, x)
    merged, w = sel(bo, do, bs, ds)
    y = decode(models, o, merged, do, ds)
    if smoke:
        torch.testing.assert_close(
            y, a.forward_variant(models, "original", o, x)[0], rtol=0, atol=1e-6
        )
    guard.check_tensor_list(dict(y=y, w=w, merged=merged), "output")
    source = (col[:, :, 0], s, base.audit.source_masks(col[:, :, 0], s))
    row = guard.pilot.score(path, y, col, pair, source, device)
    diag = dict(
        optical_mean=float(w[:, 0].mean()),
        spatial_std=float(w[:, 0].std((-2, -1)).mean()),
        deviation=float((w[:, 0] - 0.5).abs().mean()),
        saturated=float(((w[:, 0] < 0.05) | (w[:, 0] > 0.95)).float().mean()),
        base_difference=float((bo - bs).abs().mean()),
        merged_mae=float((merged - (bo + bs)).abs().mean()),
    )

    def change(z):
        alt = decode(models, o, z, do, ds)
        return float((alt - y).abs().mean() * 255)

    diag["off_mae"] = change(bo + bs)
    diag["mean_mae"] = change(sel.combine(bo, bs, w.mean((-2, -1), keepdim=True)))
    diag["swap_mae"] = change(sel(bo, ds, bs, do)[0])
    diag["shift_mae"] = change(sel(bo, do.roll(8, -1), bs, ds.roll(8, -1))[0])
    if not np.isfinite(list(diag.values())).all():
        raise FloatingPointError("Invalid intervention")
    info, private = a.layout(col[:, :, 0], s)
    ref = a.array(y)
    trials, locked = [], []
    for tag, sp, dx, roi in base.b.perturb(x, a.probes(s, info, private)):
        bb, dd = enc(sp)[:2]
        dynamic = decode(models, o, sel(bo, do, bb, dd)[0], do, dd)
        fixed = decode(models, o, sel.combine(bo, bb, w), do, dd)
        trials.append(dict(arm=arm, **tag, **effects(a.array(dynamic) - ref, dx, roi)))
        locked.append(dict(arm=arm, **tag, **effects(a.array(fixed) - ref, dx, roi)))
    for scale in (1.0, 0.5):
        for kind in base.b.PROBES:
            rows = [v for v in trials if v["scale"] == scale and v["kind"] == kind]
            for key in ("proj", "gain", "outside"):
                row["extra"][f"{kind}_{key}_{scale}"] = (
                    float(np.mean([v[key] for v in rows])) if rows else None
                )
    return dict(row, layout=info, trials=trials, locked=locked, mechanism=diag)


def inference_models(root, spec, arm, device, smoke):
    state = d.phase1_state() if smoke else load(root, spec, arm)
    models = train.build_models(device, "old_baseline")
    train.load_model_weights(models, state)
    if arm in net.ARMS:
        models["selector"] = selector(arm, device)
        if not smoke:
            models["selector"].load_state_dict(state["DGBF"])
    for module in models.values():
        module.eval().requires_grad_(False)
    return models


def summary(work, ids, records, ev, smoke):
    # The D1-C summarizer pairs C0/C1 with each new arm, plus C0 vs C1.
    c.summary(work, ids, ARMS, records, ev, smoke)
    report = work / "comparison.md"
    report.write_text(
        report.read_text(encoding="utf8").replace("P6-D1-C", "DGBF"), encoding="utf8"
    )
    a.table(
        work / "mechanism.csv",
        [
            dict(scene=i, arm=k, **records[k, i]["mechanism"])
            for k in net.ARMS
            for i in ids
        ],
    )
    locked = [
        dict(scene=i, **v)
        for k in net.ARMS
        for i in ids
        for v in records[k, i]["locked"]
    ]
    if locked:
        a.table(work / "locked_trials.csv", locked)


def evaluate(root, spec, ev, m, device, smoke=False):
    ids = ["1098"] if smoke else ev["cohorts"]["dev"]
    paths = {"C0": Path(spec["reference"]), **{k: d.ckpt(root, k, 5) for k in net.ARMS}}
    hashes = {k: p.sha(d.E4 if smoke else path) for k, path in paths.items()}
    prior = p.read(c.OLD / "plan.json")
    meta = p.read(c.OLD / "run_metadata.json")
    inputs = {i: prior["inputs"][i] for i in ids}
    plan = dict(
        training=a.digest(spec),
        evaluation=ev,
        epoch=4 if smoke else 5,
        smoke=smoke,
        ids=ids,
        inputs=inputs,
        checkpoint_hashes=hashes,
        reused={} if smoke else {"C0": "P6-D1-B B0"},
    )
    token = a.digest(plan)
    out = (
        Path("tmp") / ("dgbf_smoke_" + uuid4().hex[:10])
        if smoke
        else OUT / (token[:12] + "_e5_dev")
    )
    print("Output", out, flush=True)
    if not out.exists():
        work = out.with_name("." + out.name + "-pending")
        save_once(work / "plan.json", plan)
        records = {}
        for k in ARMS:
            models = None
            folder = work / k
            (folder / "rgb").mkdir(parents=True, exist_ok=True)
            for j, i in enumerate(ids, 1):
                dst = folder / "rgb" / (i + ".png")
                if k == "C0" and not smoke:
                    row, src = c.archived(k, i, inputs[i], meta, prior)
                else:
                    cache = folder / "cache" / i
                    if not cache.exists():
                        if models is None:
                            models = inference_models(root, spec, k, device, smoke)
                        pair = p.image_pair(m, i)
                        if [p.sha(f) for f in pair] != inputs[i]:
                            raise ValueError("Changed validation input")
                        tmp = p.stage_dir(cache)
                        target = tmp / "rgb.png"
                        data = (
                            base.measure(models, k, pair, target, device)
                            if k == "C0"
                            else measure(models, k, pair, target, device, smoke)
                        )
                        p.write(
                            tmp / "record.json",
                            dict(token=token, arm=k, scene=i, **data),
                        )
                        tmp.rename(cache)
                    row = p.read(cache / "record.json")
                    if (row["token"], row["arm"], row["scene"]) != (token, k, i):
                        raise ValueError("Cache mismatch")
                    src = cache / "rgb.png"
                if not dst.exists():
                    p.atomic_rgb(dst, src.read_bytes())
                if p.sha(dst) != row["rgb"]:
                    raise ValueError("RGB mismatch")
                records[k, i] = row
                if j == 1 or j % 8 == 0:
                    print(
                        k,
                        j,
                        i,
                        "archive" if k == "C0" and not smoke else "",
                        flush=True,
                    )
            del models
        summary(work, ids, records, ev, smoke)
        manifest = work / "selected_split_manifest.json"
        p.write(manifest, selected(m, "val", ids))
        artifacts = {
            f.relative_to(work).as_posix(): p.sha(f)
            for f in work.rglob("*")
            if f.is_file() and f.name != "run_metadata.json"
        }
        p.write(
            work / "run_metadata.json",
            dict(
                protocol=token,
                training=plan["training"],
                epoch=plan["epoch"],
                checkpoint_hashes=hashes,
                metric_profile="paper",
                output_policy=ev["policy"],
                device=d.device_identity(device),
                archive=c.OLD.as_posix(),
                reused=plan["reused"],
                manifest_sha256=p.sha(manifest),
                artifacts=artifacts,
            ),
        )
        work.rename(out)
    metadata = out / "run_metadata.json"
    meta = p.read(metadata)
    if (
        meta["protocol"] != token
        or p.read(out / "plan.json") != plan
        or any(p.sha(out / f) != h for f, h in meta["artifacts"].items())
    ):
        raise ValueError("Results changed")
    print((out / "comparison.md").read_text(encoding="utf8"), flush=True)
    if smoke:
        return
    scores = out / "registry_metrics.json"
    values = p.read(scores)
    entries = []
    for k in ARMS:
        item = entry(
            token[:12] + "-E5-DEV",
            k,
            "val",
            paths[k],
            out / "selected_split_manifest.json",
            out / k,
            metadata,
            out / k / "metrics.csv",
            len(ids),
        )
        if item["checkpoint_sha256"] != hashes[k]:
            raise ValueError("Checkpoint changed")
        item.update(
            metrics=values[k],
            metric_profile="paper",
            output_policy=ev["policy"],
            metric_source=dict(
                type="json_paths",
                path=scores.as_posix(),
                paths={n: [k, n] for n in values[k]},
            ),
        )
        entries.append(item)
    d.register_many(entries)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "mode", choices=("check", "smoke", "train", "audit", "evaluate", "all")
    )
    cli.add_argument("--device", choices=["cuda"], required=True)
    cli.add_argument("--metric-profile", choices=["paper"], required=True)
    args = cli.parse_args()
    guard.configure()
    device = d.cuda_device(args.device)
    recipe, pairs, m, spec, ev = protocol(device)
    root = ROOT / a.digest(spec)[:12]
    print(
        root,
        spec["device"]["name"],
        "FP32 E4 -> E5 train1024 dev64 reuse C0, train C1 C3",
        flush=True,
    )
    if args.mode == "check":
        for arm in net.ARMS:
            models, opts, sched = setup(arm, recipe, device, torch.Generator())
            print(
                arm,
                sum(w.numel() for w in models["selector"].parameters()),
                [(k, len(opts[k].state), sched[k].last_epoch) for k in opts],
            )
            del models, opts, sched
        return
    if args.mode == "smoke":
        return evaluate(root, spec, ev, m, device, True)
    if args.mode in ("train", "all"):
        for arm in net.ARMS:
            fit(root, spec, recipe, pairs, m, device, arm)
    if p.read(root / "protocol.json") != spec or p.read(
        root / "train_split.json"
    ) != selected(m, "train", spec["train_ids"]):
        raise ValueError("Training metadata mismatch")
    for arm in net.ARMS:
        state = load(root, spec, arm)
        if state["history"] != p.read(root / arm / "history_e5.json"):
            raise ValueError("History mismatch")
        print("Audit OK", arm, flush=True)
    if args.mode in ("evaluate", "all"):
        evaluate(root, spec, ev, m, device)


if __name__ == "__main__":
    main()
