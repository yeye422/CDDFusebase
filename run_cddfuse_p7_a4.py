"""A4-only extension of the locked P7 dev16 pilot."""

import argparse
from itertools import combinations
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

import cddfuse_p7_a4 as net
import run_cddfuse_p7 as base
from run_cddfuse_p7 import a, checks, d, p, pilot, save_once, train

PARENT = base.ROOT / "677a247b7d45"
ARCHIVE = base.OUT / "34e18144b5ba_dev16"
META_SHA = "5efc89760c6b71c62d4f4f75e38ec7ce781254e399771dee724d6d79007a9e9e"
ROOT = Path("models/cddfuse_p7_a4_v1")
OUT = Path("test_result/cddfuse_p7_a4_v1")
ARMS = ("A2", "A3", "A4", "A5")


def verify_files(folder, meta):
    for name, expected in meta["artifacts"].items():
        if p.sha(folder / name) != expected:
            raise ValueError(f"Artifact changed: {folder/name}")


def assert_match(row, expected):
    if [row["order"], row["inputs"]] != expected:
        raise ValueError("Scene order or augmented input differs from archived P7")


def protocol(device):
    cfg, pairs, m, spec = base.protocol(device)
    if p.sha(ARCHIVE / "run_metadata.json") != META_SHA:
        raise ValueError("Archived evaluation metadata changed")
    meta = p.read(ARCHIVE / "run_metadata.json")
    verify_files(ARCHIVE, meta)
    plan = p.read(ARCHIVE / "plan.json")
    token = a.digest(spec)
    if (
        spec != p.read(PARENT / "protocol.json")
        or token != meta["training"]
        or a.digest(plan) != meta["protocol"]
        or plan["ids"] != spec["pilot"]
        or plan["hashes"] != meta["checkpoint_hashes"]
        or plan["smoke"]
        or len(plan["ids"]) != 16
        or meta["metric_profile"] != "paper"
        or meta["output_policy"] != "saved_rgb_uint8_then_y"
    ):
        raise ValueError("Cannot reuse archived P7 protocol")
    if pilot.selected(m, "train", spec["train_ids"]) != p.read(
        PARENT / "train_split.json"
    ):
        raise ValueError("Training split changed")
    for i in plan["ids"]:
        if [p.sha(f) for f in p.image_pair(m, i)] != plan["inputs"][i]:
            raise ValueError(f"Validation sources changed: {i}")
    matched = {}
    for arm in base.ARMS:
        parent = None
        for e in base.EPOCHS:
            path = base.checkpoint(PARENT, arm, e)
            state = base.read_state(path, token, arm, e, parent)
            row = state["stats"]
            assert_match(row, matched.setdefault(str(e), [row["order"], row["inputs"]]))
            parent = p.sha(path)
        if parent != plan["hashes"][arm]:
            raise ValueError(f"Changed {arm} checkpoint")
    cfg.output_dir = ROOT
    cfg.run_name = "A4"
    spec["training"].update(output_dir=str(ROOT), run_name="A4")
    spec.update(
        schedule=[["A4", e] for e in base.EPOCHS],
        matched=matched,
        parent_training=token,
        archive=meta["protocol"],
        archive_metadata_sha256=META_SHA,
    )
    for f in (__file__, net.__file__):
        spec["code"][Path(f).name] = p.sha(f)
    return cfg, pairs, m, spec, plan


def fit(root, cfg, pairs, m, spec, device, audit_only=False):
    token = a.digest(spec)
    manifest = root / "train_split.json"
    split = pilot.selected(m, "train", spec["train_ids"])
    if audit_only:
        if p.read(root / "protocol.json") != spec or p.read(manifest) != split:
            raise ValueError("A4 training metadata mismatch")
    else:
        save_once(root / "protocol.json", spec)
        save_once(manifest, split)
    train.seed_everything(cfg.seed)
    model = net.A4().to(device)
    loader, gen = d.make_loader(pairs, cfg)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = train.make_schedulers({"net": opt}, cfg)["net"]
    parent = None
    for e in base.EPOCHS:
        path = base.checkpoint(root, "A4", e)
        if not path.exists() and not audit_only:
            print("Training A4", e, flush=True)
            train.seed_everything(cfg.seed + e)
            row = base.epoch(model, loader, opt, device, cfg, e)
            assert_match(row, spec["matched"][str(e)])
            sched.step()
            d.snapshot(
                path,
                dict(
                    token=token,
                    arm="A4",
                    epoch=e,
                    parent=parent,
                    model=model.state_dict(),
                    optimizer=opt.state_dict(),
                    scheduler=sched.state_dict(),
                    rng=d.capture(gen),
                    stats=row,
                ),
            )
        state = base.read_state(path, token, "A4", e, parent)
        row = state["stats"]
        assert_match(row, spec["matched"][str(e)])
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        d.restore(state["rng"], gen)
        parent = p.sha(path)
        raw = path.parent / f"history_e{e}.json"
        if audit_only:
            if p.read(raw) != row:
                raise ValueError("A4 history mismatch")
        else:
            save_once(raw, row)
            d.register_many(
                [
                    base.entry(
                        f"{token[:12]}-TRAIN-E{e}",
                        "A4",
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
        print("Verified", path, flush=True)
    return model.eval(), path


def interaction(data):
    rows = []
    rng = np.random.default_rng(42)
    for col, name in enumerate(d.METRICS):
        values = np.array([[row[0][col] for row in data[k]] for k in ARMS], dtype=float)
        x, y, z, w = values[:, np.isfinite(values).all(0)]
        delta = (w - y) - (z - x)
        n = len(delta)
        lo, hi = (
            np.quantile(delta[rng.integers(n, size=(2000, n))].mean(1), [0.025, 0.975])
            if n > 1
            else (None, None)
        )
        rows.append(
            dict(
                metric=name,
                n=n,
                free_A4_A2=(z - x).mean() if n else None,
                bounded_A5_A3=(w - y).mean() if n else None,
                interaction=delta.mean() if n else None,
                ci_low=lo,
                ci_high=hi,
            )
        )
    return rows


def collect(work, model, m, device, plan, archive_token, archive=ARCHIVE):
    token = a.digest(plan)
    ids = plan["ids"]
    data = {k: [] for k in ARMS}
    stats, trials = [], []
    names = None
    for arm in ARMS:
        for i in ids:
            fresh = arm == "A4"
            folder = (work if fresh else archive) / "cache" / arm / i
            if fresh and not folder.exists():
                if [p.sha(f) for f in p.image_pair(m, i)] != plan["inputs"][i]:
                    raise ValueError(f"Source changed: {i}")
                tmp = p.stage_dir(folder)
                rec = base.scene(model, m, i, device, tmp)
                p.write(
                    tmp / "record.json", dict(token=token, arm=arm, scene=i, data=rec)
                )
                tmp.rename(folder)
            saved = p.read(folder / "record.json")
            if (saved["token"], saved["arm"], saved["scene"]) != (
                token if fresh else archive_token,
                arm,
                i,
            ):
                raise ValueError(f"Cache mismatch {arm} {i}")
            r = saved["data"]
            target = work / arm / "rgb" / (i + ".png")
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                p.atomic_rgb(target, (folder / "rgb.png").read_bytes())
            if p.sha(target) != r["rgb"]:
                raise ValueError("RGB changed")
            if names is None:
                names = tuple(r["extra"])
            if set(names) != set(r["extra"]) or len(r["scores"]) != len(d.METRICS):
                raise ValueError("Inconsistent score schema")
            data[arm].append((r["scores"], [r["extra"][n] for n in names], ()))
            stats.append(dict(arm=arm, scene=i, **r["diagnostics"]))
            trials.extend(dict(arm=arm, scene=i, **t) for t in r["trials"])
            if fresh:
                print("A4", i, flush=True)
    a.table(work / "mechanism.csv", stats)
    if trials:
        a.table(work / "trials.csv", trials)
    a.table(work / "interaction.csv", interaction(data))
    return d.summarize(
        work,
        ids,
        data,
        list(combinations(ARMS, 2)),
        diagnostic_fields=(),
        source_metrics=names,
    )


def evaluate(model, path, m, spec, old, device):
    smoke = path is None
    ids = old["ids"][:1] if smoke else old["ids"]
    paths = {k: base.checkpoint(PARENT, k, 3) for k in base.ARMS}
    hashes = dict(old["hashes"])
    if not smoke:
        paths["A4"] = path
        hashes["A4"] = p.sha(path)
    plan = dict(
        training=a.digest(spec),
        ids=ids,
        inputs={i: old["inputs"][i] for i in ids},
        hashes=hashes,
        smoke=smoke,
        archive=spec["archive"],
        reused=list(base.ARMS),
    )
    token = a.digest(plan)
    out = (
        Path("tmp") / ("p7_a4_smoke_" + uuid4().hex[:10])
        if smoke
        else OUT / (token[:12] + "_dev16")
    )
    print("Output", out, flush=True)
    if not out.exists():
        work = out.with_name("." + out.name + "-pending")
        save_once(work / "plan.json", plan)
        scores = collect(work, model, m, device, plan, spec["archive"])
        p.write(work / "registry_metrics.json", scores)
        manifest = work / "selected_split_manifest.json"
        p.write(manifest, pilot.selected(m, "val", ids))
        artifacts = {
            f.relative_to(work).as_posix(): p.sha(f)
            for f in work.rglob("*")
            if f.is_file() and f.name != "run_metadata.json"
        }
        params = p.read(ARCHIVE / "run_metadata.json")["params"]
        params["A4"] = sum(x.numel() for x in model.parameters())
        p.write(
            work / "run_metadata.json",
            dict(
                protocol=token,
                training=plan["training"],
                checkpoint_hashes=hashes,
                parent_training=spec["parent_training"],
                archive=ARCHIVE.as_posix(),
                reused=plan["reused"],
                metric_profile="paper",
                output_policy="saved_rgb_uint8_then_y",
                params=params,
                smoke=smoke,
                device=d.device_identity(device),
                epoch=None if smoke else 3,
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
        or meta["checkpoint_hashes"] != hashes
    ):
        raise ValueError("Result mismatch")
    verify_files(out, meta)
    if smoke:
        return
    entries = []
    scores = out / "registry_metrics.json"
    values = p.read(scores)
    for arm in ARMS:
        item = base.entry(
            token[:12] + "-DEV16",
            arm,
            "val",
            paths[arm],
            out / "selected_split_manifest.json",
            out / arm,
            metadata,
            out / arm / "metrics.csv",
            len(ids),
        )
        if item["checkpoint_sha256"] != hashes[arm]:
            raise ValueError("Checkpoint changed during evaluation")
        item.update(
            metrics=values[arm],
            metric_profile="paper",
            output_policy="saved_rgb_uint8_then_y",
            metric_source=dict(
                type="json_paths",
                path=scores.as_posix(),
                paths={n: [arm, n] for n in values[arm]},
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
    checks.configure()
    device = d.cuda_device(args.device)
    cfg, pairs, m, spec, old = protocol(device)
    root = ROOT / a.digest(spec)[:12]
    print(
        root,
        spec["device"]["name"],
        "FP32 A4 only, train1024 dev16, reuse A2 A3 A5",
        flush=True,
    )
    if args.mode == "check":
        return
    if args.mode == "smoke":
        train.seed_everything(cfg.seed)
        return evaluate(net.A4().to(device).eval(), None, m, spec, old, device)
    model, path = fit(
        root, cfg, pairs, m, spec, device, audit_only=args.mode in ("audit", "evaluate")
    )
    if args.mode in ("all", "evaluate"):
        evaluate(model, path, m, spec, old, device)


if __name__ == "__main__":
    main()
