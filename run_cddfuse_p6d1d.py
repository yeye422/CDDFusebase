"""Matched E5 comparison. The P6-D1-C checkpoints and scores are read-only."""

import argparse
import csv
from pathlib import Path
from uuid import uuid4
from unittest.mock import patch
import numpy as np
import torch
import run_cddfuse_p6d1c as c
import cddfuse_p6d1d as spatial
from functools import partial
from itertools import combinations
import run_cddfuse_p6d1b as b
from run_cddfuse_p6d1b import a, d, p, guard, base, train, KEYS, save_once, selected


ROOT = Path("models/cddfuse_p6d1d_v1")
OUT = Path("test_result/cddfuse_p6d1d_v1")
OLD = c.OUT / "d56545f77a79_dev"
LOCK = "d56545f77a79ccab88da5ffdc12ab968fc107f272020858de0e6482f5b6ffbf2"
LEGACY = {"D0": "C0", "D1": "C4", "D2": "C5_C4"}
ARMS = tuple(LEGACY) + spatial.NEW
PAIRS = (
    [("D0", "D1"), ("D0", "D2"), ("D2", "D1")]
    + [(k, "D1") for k in spatial.NEW]
    + [("D0", k) for k in spatial.NEW]
    + list(combinations(spatial.NEW, 2))
)


def protocol(device):
    args, pairs, m, parent, ev = c.protocol(device)
    prior = p.read(OLD / "plan.json")
    meta = p.read(OLD / "run_metadata.json")
    if (
        a.digest(prior) != LOCK
        or meta["protocol"] != LOCK
        or prior["evaluation"] != ev
        or prior["training"] != a.digest(parent)
    ):
        raise ValueError("Wrong D1-C comparison")
    spec = dict(
        parent=parent,
        init=d.E4.as_posix(),
        init_sha=d.E4_SHA,
        train_ids=parent["train_ids"],
        fingerprints=parent["fingerprints"],
        fixed=spatial.FIXED,
        shuffle_seed=spatial.SEED,
        code={Path(f).name: p.sha(f) for f in (__file__, spatial.__file__)},
    )
    for k, arm in LEGACY.items():
        if p.sha(path_for(None, spec, k)) != prior["checkpoints"][arm]:
            raise ValueError("Checkpoint changed " + arm)
        state_for(None, spec, k)
        tables = []
        for name in ("metrics", "diagnostics"):
            rel = f"{arm}/{name}.csv"
            if p.sha(OLD / rel) != meta["artifacts"][rel]:
                raise ValueError("Archive changed " + rel)
            with (OLD / rel).open(encoding="utf-8-sig") as fh:
                tables.append({r["image"]: r for r in csv.DictReader(fh)})
        for i in ev["cohorts"]["dev"]:
            row, src = archived(
                k, i, [p.sha(x) for x in p.image_pair(m, i)], meta, prior
            )
            for table, values in zip(
                tables, (dict(zip(d.METRICS, row["scores"])), row["extra"])
            ):
                np.testing.assert_allclose(
                    [float(table[i][key] or "nan") for key in values],
                    np.asarray(list(values.values()), float),
                    rtol=0,
                    atol=1e-12,
                    equal_nan=True,
                )
            if p.sha(src) != row["rgb"]:
                raise ValueError("RGB changed " + i)
    return args, pairs, m, spec, ev


def path_for(root, spec, k):
    if k in LEGACY:
        return c.path_for(
            c.ROOT / a.digest(spec["parent"])[:12], spec["parent"], LEGACY[k]
        )
    return d.ckpt(root, k, 5)


def state_for(root, spec, k):
    if k in LEGACY:
        state = c.state_for(
            c.ROOT / a.digest(spec["parent"])[:12], spec["parent"], LEGACY[k]
        )
    else:
        state = b.load(root, k, 5, a.digest(spec))
    c.check_order(state["history"][0], spec)
    return state


def archived(k, i, source_hashes, meta, prior):
    if prior["inputs"][i] != source_hashes:
        raise ValueError("Source changed " + i)
    arm = LEGACY[k]
    src = OLD / arm / "rgb" / (i + ".png")
    if arm == "C0":
        row, _ = c.archived(
            arm,
            i,
            source_hashes,
            p.read(c.OLD / "run_metadata.json"),
            p.read(c.OLD / "plan.json"),
        )
    else:
        common = {
            key: prior[key]
            for key in ("training", "evaluation", "cohort", "ids", "inputs")
        }
        key = a.digest(
            dict(common, arm=arm, checkpoint=prior["checkpoints"][arm], smoke=False)
        )
        row = p.read(c.OUT / "cache" / key[:16] / (i + ".json"))
        if (row["token"], row["scene"], row["arm"]) != (key, i, arm):
            raise ValueError("Invalid reference")
    if row["rgb"] != meta["artifacts"][f"{arm}/rgb/{i}.png"]:
        raise ValueError("Archive changed")
    return row, src


def forward(models, arm, o, s, mask, loss, probe=False, *, generator):
    with patch.object(
        b, "components", partial(spatial.components, generator=generator)
    ):
        total, stats = c.original_forward(models, arm, o, s, mask, loss, probe)
    values = {}
    for key, v in stats.items():
        if key.endswith("_s0"):
            key = key[:-3] + "_c4"
        if key.endswith("_s3"):
            key = key[:-3] + "_candidate"
        values[key] = v
    return total, values


def entry(group, k, *args):
    item = b.entry(group, k, *args)
    item["method"] = "P6-D1-D " + k
    return item


def fit(root, spec, recipe, pairs, m, device, k):
    if k not in spatial.NEW:
        raise ValueError("No baseline training allowed")
    token = a.digest(spec)
    path = path_for(root, spec, k)
    manifest = root / "train_split.json"
    save_once(root / "protocol.json", spec)
    save_once(manifest, selected(m, "train", spec["train_ids"]))
    if not path.exists():
        args = b.copy(recipe)
        args.run_name = k
        args.output_dir = root
        train.seed_everything(42)
        loader, gen = d.make_loader(pairs, args)
        models, opts, sched = b.setup(device, args, d.phase1_state(), gen)
        gen5 = torch.Generator(device=device).manual_seed(spatial.SEED)
        with patch.object(b, "forward", partial(forward, generator=gen5)):
            row = b.epoch(models, opts, args, device, loader, path.parent, 5)
        c.check_order(row, spec)
        for name in opts:
            sched[name].step()
            for g in opts[name].param_groups:
                g["lr"] = max(g["lr"], args.min_lr)
        d.snapshot(
            path,
            dict(
                token=token,
                arm=k,
                epoch=4,
                args=vars(args),
                history=[row],
                rng=d.capture(gen),
                shuffle_state=gen5.get_state(),
                **{key: models[name].state_dict() for name, key in KEYS.items()},
                optimizers={name: opt.state_dict() for name, opt in opts.items()},
                schedulers={name: sc.state_dict() for name, sc in sched.items()},
            ),
        )
    state = state_for(root, spec, k)
    history = path.parent / "history_e5.json"
    save_once(history, state["history"])
    d.register_many(
        [
            entry(
                "QXS-P6D1D-" + token[:12] + "-TRAIN-E5",
                k,
                "train",
                path,
                manifest,
                path.parent,
                root / "protocol.json",
                history,
                len(pairs),
            )
        ]
    )
    print("Ready", path, flush=True)


def summary(out, ids, arms, records, ev, smoke=False):
    pairs = PAIRS
    names = tuple(records["D0", ids[0]]["extra"])
    samples = {}
    trials = []
    for k in arms:
        samples[k] = []
        for i in ids:
            row = records[k, i]
            if row["layout"] != records["D0", i]["layout"]:
                raise ValueError("Changed ROI")
            samples[k].append((row["scores"], [row["extra"][n] for n in names], ()))
            trials.extend(dict(scene=i, **dict(v, arm=k)) for v in row["trials"])
    a.table(out / "trials.csv", trials)
    scores = d.summarize(
        out, ids, samples, pairs, diagnostic_fields=(), source_metrics=names
    )
    p.write(out / "registry_metrics.json", scores)
    changes = []
    flags = []
    for j, name in enumerate((*d.METRICS, *names)):
        data = np.array([[(*v[0], *v[1])[j] for v in samples[k]] for k in arms], float)
        for layer in ("all", "HH", "LL", "HL", "LH"):
            valid = np.isfinite(data).all(0) & np.array(
                [layer == "all" or ev["strata"].get(i) == layer for i in ids]
            )
            n = int(valid.sum())
            if not n:
                continue
            idx = np.random.default_rng(42).integers(n, size=(2000, n))
            for u, v in pairs:
                delta = (data[arms.index(v)] - data[arms.index(u)])[valid]
                lo, hi = (
                    np.quantile(delta[idx].mean(1), [0.025, 0.975])
                    if n > 1
                    else (None, None)
                )
                changes.append(
                    dict(
                        stratum=layer,
                        metric=name,
                        contrast=v + "-" + u,
                        n=n,
                        delta=delta.mean(),
                        ci_low=lo,
                        ci_high=hi,
                        increases=int((delta > 0).sum()),
                    )
                )
    a.table(out / "contrasts.csv", changes)
    fields = (
        "sar_private_S_projection",
        "sar_private_S_overshoot",
        "grain_gain_1.0",
        "point_proj_1.0",
        "line_proj_1.0",
    )
    for i in ids:
        if any(records[k, i]["extra"][h] is None for k in arms for h in fields):
            continue
        for u, v in pairs:
            proj, over, grain, point, line = [
                records[v, i]["extra"][h] - records[u, i]["extra"][h] for h in fields
            ]
            flags.append(
                [
                    i,
                    u,
                    v,
                    proj,
                    over,
                    grain,
                    point,
                    line,
                    int(over < 0 and proj >= -0.01),
                    int(grain < 0 and min(point, line) >= 0),
                ]
            )
    p.rows(
        out / "joint.csv",
        "scene control candidate projection overshoot grain point line reduced_and_retained grain_down_both_retained".split(),
        flags,
    )
    lines = [
        "# P6-D1-D E4 单景接口检查" if smoke else "# P6-D1-D E5",
        "",
        "|组|EN|MI|FMI|SCD|Qabf|Nabf|VIF|MS-SSIM|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in arms:
        lines.append(
            "|"
            + k
            + "|"
            + "|".join(
                f"{scores[k][n]:.5f}" if n in scores[k] else "—"
                for n in "EN MI FMI SCD Qabf Nabf VIF MS_SSIM".split()
            )
            + "|"
        )
    (out / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def evaluate(root, spec, ev, m, device, cohort, arms, smoke=False):
    ids = ["4666"] if smoke else ev["cohorts"][cohort]
    hashes = {k: p.sha(path_for(root, spec, k)) for k in arms} if not smoke else {}
    common = dict(
        training=a.digest(spec),
        evaluation=ev,
        cohort=cohort,
        ids=ids,
        inputs={i: [p.sha(x) for x in p.image_pair(m, i)] for i in ids},
    )
    reuse = not smoke and cohort == "dev"
    plan = dict(
        common, checkpoints=hashes, archive=LOCK if reuse else None, smoke=smoke
    )
    token = a.digest(plan)
    out = OUT / ("smoke_" + uuid4().hex[:12] if smoke else token[:12] + "_" + cohort)
    print(out, flush=True)
    if not out.exists():
        work = out.with_name("." + out.name + "-pending")
        save_once(work / "plan.json", plan)
        prior = p.read(OLD / "plan.json")
        meta = p.read(OLD / "run_metadata.json")
        records = {}
        for k in arms:
            folder = work / k
            (folder / "rgb").mkdir(parents=True, exist_ok=True)
            models = None
            key = a.digest(dict(common, arm=k, checkpoint=hashes.get(k), smoke=smoke))
            cache = work / k if smoke else OUT / "cache" / key[:16]
            cache.mkdir(parents=True, exist_ok=True)
            for j, i in enumerate(ids, 1):
                if reuse and k in LEGACY:
                    row, src = archived(k, i, common["inputs"][i], meta, prior)
                else:
                    src = cache / (i + ".png")
                    js = cache / (i + ".json")
                    if not js.exists():
                        if models is None:
                            state = (
                                d.phase1_state() if smoke else state_for(root, spec, k)
                            )
                            models = train.build_models(device, "old_baseline")
                            train.load_model_weights(models, state)
                            for model in models.values():
                                model.eval().requires_grad_(False)
                        pair = p.image_pair(m, i)
                        if common["inputs"][i] != [p.sha(x) for x in pair]:
                            raise ValueError("Source changed")
                        if src.exists():
                            src.rename(src.with_suffix("." + uuid4().hex + ".bak"))
                        result = base.measure(models, k, pair, src, device)
                        save_once(js, dict(token=key, arm=k, scene=i, **result))
                    row = p.read(js)
                    if (row["token"], row["arm"], row["scene"]) != (key, k, i):
                        raise ValueError("Cache mismatch")
                dst = folder / "rgb" / (i + ".png")
                if not dst.exists():
                    p.atomic_rgb(dst, src.read_bytes())
                if p.sha(dst) != row["rgb"]:
                    raise ValueError("Wrong RGB " + i)
                records[k, i] = row
                if j == 1 or j % 8 == 0:
                    print(
                        k,
                        cohort,
                        j,
                        "archive" if reuse and k in LEGACY else "",
                        flush=True,
                    )
            del models
        summary(work, ids, arms, records, ev, smoke)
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
                epoch=4 if smoke else 5,
                cohort=cohort,
                checkpoint_hashes=hashes,
                device=d.device_identity(device),
                metric_profile="paper",
                output_policy=ev["policy"],
                manifest_sha256=p.sha(manifest),
                artifacts=artifacts,
            ),
        )
        work.rename(out)
    if smoke:
        return
    metadata = out / "run_metadata.json"
    meta = p.read(metadata)
    if meta["protocol"] != token or any(
        p.sha(out / k) != h for k, h in meta["artifacts"].items()
    ):
        raise ValueError("Result changed")
    scores = out / "registry_metrics.json"
    entries = []
    for k, v in p.read(scores).items():
        item = entry(
            f"QXS-P6D1D-{token[:12]}-E5-{cohort.upper()}",
            k,
            "val",
            path_for(root, spec, k),
            out / "selected_split_manifest.json",
            out / k,
            metadata,
            out / k / "metrics.csv",
            len(ids),
        )
        item.update(
            metrics=v,
            metric_profile="paper",
            output_policy=ev["policy"],
            metric_source=dict(
                type="json_paths", path=scores.as_posix(), paths={h: [k, h] for h in v}
            ),
        )
        entries.append(item)
    d.register_many(entries)
    print((out / "comparison.md").read_text(encoding="utf8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["check", "smoke", "all", "train", "evaluate"])
    parser.add_argument("--cohort", choices=["dev", "confirm"], default="dev")
    parser.add_argument("--device", choices=["cuda"], required=True)
    parser.add_argument("--metric-profile", choices=["paper"], required=True)
    cli = parser.parse_args()
    guard.configure()
    device = d.cuda_device(cli.device)
    args, pairs, m, spec, ev = protocol(device)
    root = ROOT / a.digest(spec)[:12]
    print(
        root,
        spec["parent"]["device"]["name"],
        "reuse",
        LEGACY,
        "new",
        spatial.NEW,
        flush=True,
    )
    if cli.mode == "check":
        b.setup(device, args, d.phase1_state(), torch.Generator())
        print("E4 restored, three archived controls verified")
        return
    if cli.mode == "smoke":
        return evaluate(root, spec, ev, m, device, "smoke", ARMS, True)
    if cli.mode in ("all", "train"):
        for k in spatial.NEW:
            fit(root, spec, args, pairs, m, device, k)
    if cli.mode in ("all", "evaluate"):
        if p.read(root / "protocol.json") != spec:
            raise ValueError("Training protocol mismatch")
        evaluate(root, spec, ev, m, device, cli.cohort, ARMS)


if __name__ == "__main__":
    main()
