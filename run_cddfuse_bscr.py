"""BSCR E4 -> E5 S0 pilot. Reuse C0 E5 RGB, scores and SAR responses."""

import argparse
import csv
from collections import defaultdict
from copy import copy
from itertools import combinations
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import torch

import cddfuse_bscr as net
import run_cddfuse_stage_audit as stage
from run_cddfuse_dgbf import a, b, c, d, p, guard, base, train, save_once, selected
from run_dgbf_mechanism import old, verified

ROOT = Path("models/cddfuse_bscr_v1")
OUT = Path("test_result/cddfuse_bscr_v1")
NEW = ("R1", "R2", "R3")
ARMS = ("R0", *NEW)
STAGE = stage.OUT / "6989a039d018_dev64"
LOCK = "80a463c83becfd80e3e070f7f97e02b91b341c8e241aface7ba9a8941c82583c"
ROUTES = ("base", "detail", "total", "matched_base", "matched_detail")
FIELDS = ("proj", "gain", "outside")


def protocol(device):
    recipe, pairs, m, spec, ev = old.protocol(device)
    plan = verified(STAGE, LOCK)
    ids = ev["cohorts"]["dev"]
    if (
        plan["ids"] != ids
        or plan["hashes"]["S0_normal"] != spec["reference_sha"]
        or plan["evaluation"] != ev
        or plan["inputs"] != p.read(c.OLD / "plan.json")["inputs"]
    ):
        raise ValueError("Different R0 stage protocol")
    probes = archived_probes(ids)
    for i in ids:
        reference = p.read(c.OLD / "B0" / (i + ".json"))
        if not probes[i] or tags(reference["trials"]) != tags(probes[i]):
            raise ValueError("Unpaired baseline probes " + i)
    spec.update(
        arms=list(NEW),
        stage_archive=LOCK,
        code={
            Path(f).name: p.sha(f)
            for f in (__file__, net.__file__, stage.__file__, old.__file__, c.__file__)
        },
    )
    return recipe, pairs, m, spec, ev


def wrap(models, arm, device):
    if arm not in NEW:
        raise ValueError(arm)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        dec = net.BSCRDecoder(models["decoder"], arm).to(device)
    models["decoder"] = dec
    return [v for n, v in dec.named_parameters() if not n.startswith("original.")]


def setup(arm, args, device, gen):
    models, opts, sched = b.setup(device, args, d.phase1_state(), gen)
    extra = wrap(models, arm, device)
    (group,) = opts["decoder"].param_groups
    group["params"].extend(extra)
    if {id(w) for w in group["params"]} != {
        id(w) for w in models["decoder"].parameters()
    }:
        raise ValueError("Decoder optimizer mismatch")
    return models, opts, sched


def check_adam(opt, steps):
    ids = opt["param_groups"][0]["params"]
    if (
        len(ids) != len(steps)
        or set(ids) != set(opt["state"])
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Missing Adam parameters")
    for i, n in zip(ids, steps):
        row = opt["state"][i]
        if int(row["step"]) != n:
            raise ValueError("Adam step mismatch")
        guard.check_tensor_list({k: row[k] for k in ("exp_avg", "exp_avg_sq")}, "Adam")
        if n == 128 and not bool(row["exp_avg_sq"].any()):
            raise ValueError("Inactive new parameter")


def load(root, spec, arm):
    state = d.load_state(d.ckpt(root, arm, 5))
    if (state["token"], state["arm"], state["epoch"], state["args"]["amp"]) != (
        a.digest(spec),
        arm,
        4,
        False,
    ):
        raise ValueError("Checkpoint mismatch")
    (row,) = state["history"]
    c.check_order(row, spec)
    models = train.build_models("cpu", "old_baseline")
    extra = wrap(models, arm, "cpu")
    for k, key in b.KEYS.items():
        models[k].load_state_dict(state[key])
        guard.check_tensor_list(state[key], k)
        count = len(list(models[k].parameters()))
        fresh = len(extra) if k == "decoder" else 0
        steps = 4128 if k in ("encoder", "decoder") else 128
        check_adam(state["optimizers"][k], [steps] * (count - fresh) + [128] * fresh)
    return state


def entry(group, arm, *args):
    row = b.entry("QXS-BSCR-" + group, arm, *args)
    row["method"] = "BSCR " + arm if arm != "R0" else "CDDFuse C0+S0 (P6-D1-B B0)"
    return row


def fit(root, spec, recipe, pairs, m, device, arm):
    if arm not in NEW:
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
        # The archived epoch uses run_name for both logging and loss lookup.
        print("Training", arm, "with B0/S0", flush=True)
        with patch.dict(b.DESIGN, {arm: b.DESIGN["B0"]}):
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
                **{v: models[k].state_dict() for k, v in b.KEYS.items()},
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


def archived_probes(ids):
    rows = defaultdict(list)
    with (STAGE / "trials.csv").open(encoding="utf-8-sig") as f:
        for t in csv.DictReader(f):
            if t["arm"] == "S0" and t["source"] == "sar" and t["scene"] in ids:
                row = {k: t[k] for k in stage.TAGS}
                row.update(
                    {r + "_" + f: float(t[r + "_" + f]) for r in ROUTES for f in FIELDS}
                )
                rows[t["scene"]].append(row)
    return rows


def tags(rows):
    return [tuple(str(t[k]) for k in stage.TAGS) for t in rows]


def inference_models(root, spec, arm, device, smoke):
    state = d.phase1_state() if smoke else load(root, spec, arm)
    models = train.build_models(device, "old_baseline")
    if smoke:
        train.load_model_weights(models, state)
        if arm != "R0":
            wrap(models, arm, device)
    else:
        wrap(models, arm, device)
        for k, key in b.KEYS.items():
            models[k].load_state_dict(state[key])
    for module in models.values():
        module.eval().requires_grad_(False)
    return models


@torch.inference_mode()
def measure(models, arm, pair, path, device, smoke):
    _, s, col, (o, x) = d.source_pair(pair, device)
    enc, dec = models["encoder"], models["decoder"]
    bo, do = enc(o)[:2]

    def fuse(z):
        bs, ds = enc(z)[:2]
        return models["base_fuse"](bo + bs), models["detail_fuse"](do + ds)

    def output(u, v):
        return a.array(dec(o, u, v)[0])

    u, v = fuse(x)
    y = dec(o, u, v)[0]
    if smoke and arm != "R0":
        torch.testing.assert_close(y, dec.original(o, u, v)[0], rtol=0, atol=0)
    guard.check_tensor_list({"y": y}, "output")
    ctx = (col[:, :, 0], s, base.audit.source_masks(col[:, :, 0], s))
    row = guard.pilot.score(path, y, col, pair, ctx, device)
    info, private = a.layout(col[:, :, 0], s)
    ref = a.array(y)
    trials = []
    for tag, sp, dx, roi in base.b.perturb(x, a.probes(s, info, private)):
        up, vp = fuse(sp)
        cb, cd, _, total, _ = a.effects(
            ref, output(up, v), output(u, vp), output(up, vp)
        )
        db, dd = stage.equalize([up - u, vp - v])
        trial = dict(tag)
        for route, z in zip(
            ROUTES, (cb, cd, total, output(u + db, v) - ref, output(u, v + dd) - ref)
        ):
            for key, val in old.effects(z, dx, roi).items():
                trial[route + "_" + key] = val
        trials.append(trial)
    return dict(row, layout=info, trials=trials)


def diagnostics(row):
    result = {
        k: row["extra"][k]
        for k in ("sar_private_S_projection", "sar_private_S_overshoot")
    }
    for scale in (1.0, 0.5):
        groups = defaultdict(list)
        for t in row["trials"]:
            if float(t["scale"]) != scale:
                continue
            for route in ROUTES:
                key = f"{t['kind']}_{route}_"
                proj, gain, outside = [t[route + "_" + n] for n in FIELDS]
                if not np.isfinite([proj, gain, outside]).all():
                    raise ValueError("Nonfinite response")
                for n, val in zip(FIELDS, (proj, gain, outside)):
                    groups[key + n].append(val)
                groups[key + "cos"].append(proj / gain if gain else np.nan)
                groups[key + "outside_fraction"].append(
                    (outside / gain) ** 2 if gain else np.nan
                )
        for name in ("cos", "outside_fraction"):
            for route in ("detail", "matched_detail"):
                key = f"_{route}_{name}"
                groups["point_line" + key] = [
                    np.mean(groups[k + key]) for k in ("point", "line")
                ]
        for name, vals in groups.items():
            result[f"{name}_{scale}"] = (
                float(np.mean(vals)) if vals and np.isfinite(vals).all() else None
            )
    return result


def summary(work, ids, records, smoke):
    trials = []
    samples = {k: [] for k in ARMS}
    names = sorted(set().union(*(diagnostics(records["R0", i]) for i in ids)))
    for i in ids:
        ref = records["R0", i]
        for k in ARMS:
            row = records[k, i]
            if (
                not row["trials"]
                or tags(row["trials"]) != tags(ref["trials"])
                or row["layout"] != ref["layout"]
                or len(row["scores"]) != 14
            ):
                raise ValueError("Unpaired scene " + i)
            diag = diagnostics(row)
            samples[k].append((row["scores"], [diag.get(n) for n in names], ()))
            for t in row["trials"]:
                trials.append(dict(scene=i, arm=k, **{n: t[n] for n in sorted(t)}))
    a.table(work / "sar_trials.csv", trials)
    pairs = list(combinations(ARMS, 2))
    means = d.summarize(
        work, ids, samples, (), diagnostic_fields=(), source_metrics=names
    )
    p.write(work / "registry_metrics.json", means)
    lines = [
        "# BSCR " + ("E4 单景接口检查" if smoke else "E5 开发集配对比较"),
        "",
        "各指标仅使用四组共同有限的场景。差值按后组减前组计算。共同场景超过一景时按景配对重采样 10000 次。",
        "",
        "|指标|共同景数|R0|R1|R2|R3|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    contrasts = []
    values = np.array(
        [[(*scores, *extra) for scores, extra, _ in samples[k]] for k in ARMS], float
    )
    for j, name in enumerate((*d.METRICS, *names)):
        data = values[:, :, j]
        data = data[:, np.isfinite(data).all(0)]
        n = data.shape[1]
        if name in d.METRICS or name in (
            "point_line_detail_cos_1.0",
            "point_line_detail_outside_fraction_1.0",
            "grain_total_gain_1.0",
            "grain_base_proj_1.0",
            "sar_private_S_projection",
            "sar_private_S_overshoot",
        ):
            lines.append(
                f"|{name}|{n}|"
                + "|".join(f"{x.mean():.6f}" if n else "—" for x in data)
                + "|"
            )
        idx = np.random.default_rng(42).integers(n, size=(10000, n)) if n > 1 else None
        for u, v in pairs:
            delta = data[ARMS.index(v)] - data[ARMS.index(u)]
            lo, hi = (
                np.quantile(delta[idx].mean(1), [0.025, 0.975])
                if n > 1
                else (None, None)
            )
            contrasts.append(
                dict(
                    metric=name,
                    contrast=v + "-" + u,
                    n=n,
                    delta=delta.mean() if n else None,
                    ci_low=lo,
                    ci_high=hi,
                    increases=int((delta > 0).sum()),
                )
            )
    # Replace the empty comparisons header from the common scoring helper.
    a.table(work / "paired_comparison.csv", contrasts)
    (work / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def evaluate(root, spec, ev, m, device, smoke=False):
    ids = ["1098"] if smoke else ev["cohorts"]["dev"]
    paths = {"R0": Path(spec["reference"]), **{k: d.ckpt(root, k, 5) for k in NEW}}
    probes = archived_probes(ids) if not smoke else {}
    hashes = {k: p.sha(d.E4 if smoke else path) for k, path in paths.items()}
    prior = p.read(c.OLD / "plan.json")
    meta = p.read(c.OLD / "run_metadata.json")
    inputs = {i: prior["inputs"][i] for i in ids}
    for i in ids:
        if [p.sha(f) for f in p.image_pair(m, i)] != inputs[i]:
            raise ValueError("Changed input " + i)
    plan = dict(
        stage_archive=LOCK,
        training=a.digest(spec),
        evaluation=ev,
        epoch=4 if smoke else 5,
        smoke=smoke,
        ids=ids,
        inputs=inputs,
        checkpoint_hashes=hashes,
        reused={} if smoke else {"R0": "P6-D1-B B0"},
    )
    token = a.digest(plan)
    out = (
        Path("tmp") / ("bscr_smoke_" + uuid4().hex[:10])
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
                if k == "R0" and not smoke:
                    row, src = c.archived("C0", i, inputs[i], meta, prior)
                    if tags(row["trials"]) != tags(probes[i]):
                        raise ValueError("Changed R0 probes")
                    row = dict(row, trials=probes[i])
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
                        data = measure(models, k, pair, target, device, smoke)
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
                        "archive" if k == "R0" and not smoke else "",
                        flush=True,
                    )
            del models
        summary(work, ids, records, smoke)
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
        "FP32 E4 -> E5 train1024 dev64 reuse R0, train R1 R2 R3",
        flush=True,
    )
    if args.mode == "check":
        for arm in NEW:
            models, opts, sched = setup(arm, recipe, device, torch.Generator())
            print(
                arm,
                sum(
                    w.numel()
                    for n, w in models["decoder"].named_parameters()
                    if not n.startswith("original.")
                ),
                [(k, len(opts[k].state), sched[k].last_epoch) for k in opts],
            )
            del models, opts, sched
        return
    if args.mode == "smoke":
        return evaluate(root, spec, ev, m, device, True)
    if args.mode in ("train", "all"):
        for arm in NEW:
            fit(root, spec, recipe, pairs, m, device, arm)
    if p.read(root / "protocol.json") != spec or p.read(
        root / "train_split.json"
    ) != selected(m, "train", spec["train_ids"]):
        raise ValueError("Training metadata mismatch")
    for arm in NEW:
        state = load(root, spec, arm)
        if state["history"] != p.read(root / arm / "history_e5.json"):
            raise ValueError("History mismatch")
        print("Audit OK", arm, flush=True)
    if args.mode in ("evaluate", "all"):
        evaluate(root, spec, ev, m, device)


if __name__ == "__main__":
    main()
