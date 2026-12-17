"""Matched E5 comparison. The P6-D1-B checkpoints and scores are read-only."""

import argparse
from pathlib import Path
from uuid import uuid4
from unittest.mock import patch
import numpy as np
import torch
import cddfuse_p6d1c as loss_c
import run_cddfuse_p6d1b as b
from run_cddfuse_p6d1b import a, d, p, guard, base, train, KEYS, save_once, selected

ROOT = Path("models/cddfuse_p6d1c_v1")
OUT = Path("test_result/cddfuse_p6d1c_v1")
OLD = b.OUT / "baebe0488f03_e5_dev"
LOCK = "baebe0488f03ab4cd2fb4cf54c1474a653bb0055d2859497f540a5394bb88946"
LEGACY = {"C0": "B0", "C1": "B1"}
CORE = tuple(LEGACY) + loss_c.CANDIDATES


def protocol(device):
    args, pairs, m, original, ev = b.protocol(device)
    parent = b.ROOT / ev["training"][:12]
    plan = p.read(OLD / "plan.json")
    meta = p.read(OLD / "run_metadata.json")
    if (
        a.digest(plan) != LOCK
        or meta["protocol"] != LOCK
        or plan["ev"] != ev
        or p.read(parent / "protocol.json") != original
    ):
        raise ValueError("P6-D1-B recipe changed")
    fingerprints = set()
    for arm in LEGACY.values():
        if p.sha(d.ckpt(parent, arm, 5)) != plan["checkpoint_hashes"][arm]:
            raise ValueError(arm)
        record = b.load(parent, arm, 5, ev["training"])["history"][0]
        fingerprints.add((record["sample_order"], record["augmented_sha"]))
    if len(fingerprints) != 1:
        raise ValueError("B0/B1 use different samples")
    for k in LEGACY:
        for i in ev["cohorts"]["dev"]:
            row, src = archived(k, i, plan["inputs"][i], meta, plan)
            if p.sha(src) != row["rgb"]:
                raise ValueError("Changed baseline RGB " + i)
    spec = dict(
        parent=ev["training"],
        init=d.E4.as_posix(),
        init_sha=d.E4_SHA,
        train_ids=original["train_ids"],
        recipe=original["recipe"],
        fingerprints=list(fingerprints.pop()),
        device=original["device"],
        code={Path(f).name: p.sha(f) for f in [__file__, loss_c.__file__]},
    )
    return args, pairs, m, spec, ev


def path_for(root, spec, k):
    if k in LEGACY:
        return d.ckpt(b.ROOT / spec["parent"][:12], LEGACY[k], 5)
    return d.ckpt(root, k, 5)


def state_for(root, spec, k):
    if k in LEGACY:
        return b.load(b.ROOT / spec["parent"][:12], LEGACY[k], 5, spec["parent"])
    state = b.load(root, k, 5, a.digest(spec))
    check_order(state["history"][0], spec)
    return state


def check_order(row, spec):
    if (
        [row["sample_order"], row["augmented_sha"]] != spec["fingerprints"]
        or row["optimizer_steps"] != 128
        or row["skipped"]
    ):
        raise ValueError("Training order, augmentation or update count mismatch")


def entry(group, k, *args):
    item = b.entry(group, k, *args)
    item["method"] = "P6-D1-C " + k
    return item


def forward(models, arm, o, s, mask, loss, probe=False):
    with patch.object(b, "components", loss_c.components):
        total, stats = original_forward(models, arm, o, s, mask, loss, probe)
    return total, {
        key.removesuffix("_s3") + "_candidate" if key.endswith("_s3") else key: v
        for key, v in stats.items()
    }


original_forward = b.forward


def fit(root, spec, recipe, pairs, m, device, k):
    if k not in loss_c.CANDIDATES and k not in ["C5_" + v for v in loss_c.CANDIDATES]:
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
        with patch.object(b, "forward", forward):
            row = b.epoch(models, opts, args, device, loader, path.parent, 5)
        check_order(row, spec)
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
                "QXS-P6D1C-" + token[:12] + "-TRAIN-E5",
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


def archived(k, i, source_hashes, meta, prior):
    arm = LEGACY[k]
    rel = f"{arm}/{i}.json"
    path = OLD / rel
    if prior["inputs"][i] != source_hashes or meta["artifacts"][rel] != p.sha(path):
        raise ValueError("Changed reference " + i)
    row = p.read(path)
    if (row["token"], row["arm"], row["scene"]) != (LOCK, arm, i):
        raise ValueError("Wrong baseline")
    return row, OLD / arm / "rgb" / (i + ".png")


def summary(out, ids, arms, records, ev, smoke=False):
    pairs = [(k, v) for v in arms for k in LEGACY if v not in LEGACY] + [("C0", "C1")]
    if arms[-1].startswith("C5_"):
        pairs.append((arms[-1][3:], arms[-1]))
    names = tuple(records["C0", ids[0]]["extra"])
    samples = {}
    trials = []
    for k in arms:
        samples[k] = []
        for i in ids:
            row = records[k, i]
            if row["layout"] != records["C0", i]["layout"]:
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
        "# P6-D1-C E4 单景接口检查" if smoke else "# P6-D1-C E5",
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
            f"QXS-P6D1C-{token[:12]}-E5-{cohort.upper()}",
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
    parser.add_argument("--match", choices=loss_c.CANDIDATES)
    parser.add_argument("--cohort", choices=["dev", "confirm"], default="dev")
    parser.add_argument("--device", choices=["cuda"], required=True)
    parser.add_argument("--metric-profile", choices=["paper"], required=True)
    cli = parser.parse_args()
    guard.configure()
    device = d.cuda_device(cli.device)
    args, pairs, m, spec, ev = protocol(device)
    root = ROOT / a.digest(spec)[:12]
    arms = CORE + (("C5_" + cli.match,) if cli.match else ())
    print(root, spec["device"]["name"], arms, flush=True)
    if cli.mode == "check":
        b.setup(device, args, d.phase1_state(), torch.Generator())
        print("E4 restored, S0/S3 archives verified")
        return
    if cli.mode == "smoke":
        return evaluate(root, spec, ev, m, device, "smoke", arms, True)
    if cli.mode in ("all", "train"):
        for k in arms[2:]:
            fit(root, spec, args, pairs, m, device, k)
    if cli.mode in ("all", "evaluate"):
        if p.read(root / "protocol.json") != spec:
            raise ValueError("Training protocol mismatch")
        evaluate(root, spec, ev, m, device, cli.cohort, arms)


if __name__ == "__main__":
    main()
