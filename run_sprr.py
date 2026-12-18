"""SPRR S0 dev64 screen. Train only the three new decoders, from scratch with all modules."""

import argparse
import json
from copy import copy
from itertools import combinations
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

import cddfuse_sprr as net
import run_e16_optical_paths as paths
import run_dgbf_mechanism as archive
from run_cddfuse_bscr import a, b, c, d, p, guard, old, train, save_once, selected
from cddfuse_lwpd_amp import fp32_cc

ROOT = Path("models/sprr_s0_v1")
OUT = Path("test_result/sprr_s0_v1")
CONTROL = "SPRR0"
ARMS = (CONTROL, *net.ARMS)


def protocol(device):
    second, pairs, m, ref, ev = old.protocol(device)
    first = d.control.control_args()
    config = p.read(d.E4.parent / "config.json")
    for key, value in vars(first).items():
        if isinstance(value, Path):
            value = value.resolve()
            saved = Path(config[key]).resolve()
        else:
            saved = config[key]
        if value != saved:
            raise ValueError("Changed phase I recipe: " + key)
    if (
        first.init_checkpoint,
        first.resume,
        first.amp,
        first.phase1_epochs,
        first.accumulation_steps,
        first.seed,
        first.training_policy,
    ) != ("none", None, True, 4, 8, 42, "all"):
        raise ValueError("Expected scratch reconstruction")
    splits, _ = d.manifest_pairs(p.DATA, p.MANIFEST)
    if (len(splits["train"]), len(splits["val"])) != (8000, 1000):
        raise ValueError("Changed full split")
    for args in (first, second):
        args.output_dir = ROOT
        args.init_checkpoint = "none"
        args.epochs = 5
    spec = dict(
        reference=ref,
        manifest=p.SPLIT_SHA,
        arms=list(net.ARMS),
        phase1=json.loads(json.dumps(vars(first), default=str)),
        phase2=json.loads(json.dumps(vars(second), default=str)),
        code={
            Path(f).name: p.sha(f)
            for f in (
                __file__,
                net.__file__,
                "net.py",
                train.__file__,
                d.full.__file__,
                b.__file__,
                "cddfuse_lwpd_amp.py",
            )
        },
    )
    return ROOT / a.digest(spec)[:12], spec, first, second, splits, pairs, m, ev


def build(arm, device):
    train.seed_everything(42)
    models = train.build_models(device, "old_baseline")
    if arm != CONTROL:
        models["decoder"] = net.Decoder(models["decoder"], arm).to(device)
    train.configure_trainability(models, "all")
    return models


def load(root, spec, arm, n):
    if arm == CONTROL:
        if n != 5:
            raise ValueError("Only archived E5 is used")
        return d.load_state(Path(spec["reference"]["reference"]))
    state = d.load_state(d.ckpt(root, arm, n))
    if (state["token"], state["arm"], state["epoch"], len(state["history"])) != (
        a.digest(spec),
        arm,
        n - 1,
        n,
    ):
        raise ValueError("Checkpoint mismatch")
    for j, row in enumerate(state["history"][:4], 1):
        if row["epoch"] != j or not 0 < row["train"]["optimizer_steps"] <= 1000:
            raise ValueError("Incomplete phase I")
    if n == 5:
        c.check_order(state["history"][-1], spec["reference"])
    first_steps = sum(row["train"]["optimizer_steps"] for row in state["history"][:4])
    for k, key in b.KEYS.items():
        guard.check_tensor_list(state[key], k)
        count = (first_steps if k in ("encoder", "decoder") else 0) + (
            128 if n == 5 else 0
        )
        opt = state["optimizers"][k]
        if len(opt["state"]) != (
            len(opt["param_groups"][0]["params"]) if count else 0
        ) or any(int(t["step"]) != count for t in opt["state"].values()):
            raise ValueError("Wrong Adam steps " + k)
    return state


def fit(arm, device, root, spec, first, second, splits, pairs, m, ev):
    if arm not in net.ARMS:
        raise ValueError("No baseline training")
    save_once(root / "protocol.json", spec)
    manifest = root / "fusion_split.json"
    save_once(manifest, selected(m, "train", spec["reference"]["train_ids"]))
    folder = root / arm
    checkpoints = [d.ckpt(root, arm, n) for n in range(1, 6)]
    done = sum(x.exists() for x in checkpoints)
    if not all(x.exists() for x in checkpoints[:done]):
        raise ValueError("Noncontiguous epochs")
    state = load(root, spec, arm, done) if done else None
    if done < 5:
        models = build(arm, device)
        opts = train.make_optimizers(models, first)
        sched = train.make_schedulers(opts, first)
        scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)
        history = []
        loader, gen = d.make_loader(splits["train"], first)
        val = DataLoader(
            d.full.FullImageDataset(
                splits["val"],
                patch_size=first.patch_size,
                training=False,
                augment=False,
                invalid_threshold=first.invalid_threshold,
                min_valid_fraction=first.min_valid_fraction,
            ),
            batch_size=1,
            pin_memory=True,
        )
        loss = d.FP32Losses().to(device)
        if state:
            train.load_model_weights(models, state)
            for k in opts:
                opts[k].load_state_dict(state["optimizers"][k])
                sched[k].load_state_dict(state["schedulers"][k])
            scaler.load_state_dict(state["scaler"])
            d.restore(state["rng"], gen)
            history = state["history"]
        for n in range(done + 1, 6):
            args = copy(first if n <= 4 else second)
            args.run_name = arm
            args.output_dir = root
            args.sprr = arm
            print(arm, "epoch", n, flush=True)
            if n <= 4:
                with patch.object(train, "cc", fp32_cc):
                    tr = d.full.full_image_epoch(
                        models, loss, loader, device, 1, args, opts, scaler
                    )
                    va = d.full.full_image_epoch(models, loss, val, device, 1, args)
                if (
                    not tr["optimizer_steps"]
                    or not np.isfinite([*tr.values(), *va.values()]).all()
                ):
                    raise FloatingPointError("Invalid reconstruction")
                row = dict(
                    epoch=n, train=tr, val=va, skipped=1000 - tr["optimizer_steps"]
                )
            else:
                train.seed_everything(42)
                loader, gen = d.make_loader(pairs, args)
                with patch.dict(b.DESIGN, {arm: b.DESIGN["B0"]}):
                    row = b.epoch(models, opts, args, device, loader, folder, 5)
                c.check_order(row, spec["reference"])
            for k in train.active_names(models, 1 if n <= 4 else 2):
                sched[k].step()
                for group in opts[k].param_groups:
                    group["lr"] = max(group["lr"], args.min_lr)
            history.append(row)
            d.snapshot(
                checkpoints[n - 1],
                dict(
                    token=a.digest(spec),
                    arm=arm,
                    epoch=n - 1,
                    args=vars(args),
                    history=history,
                    rng=d.capture(gen),
                    **{v: models[k].state_dict() for k, v in b.KEYS.items()},
                    optimizers={k: v.state_dict() for k, v in opts.items()},
                    schedulers={k: v.state_dict() for k, v in sched.items()},
                    scaler=scaler.state_dict(),
                ),
            )
            state = load(root, spec, arm, n)
            print("Verified", checkpoints[n - 1], flush=True)
    raw = folder / "history.json"
    save_once(raw, state["history"])
    entries = []
    for n, split, count in ((4, p.MANIFEST, 8000), (5, manifest, 1024)):
        item = guard.pilot.entry(
            f"QXS-SPRR-{root.name}-TRAIN-E{n}",
            arm,
            "train",
            checkpoints[n - 1],
            split,
            folder,
            root / "protocol.json",
            raw,
            count,
        )
        item["method"] = f"{arm} scratch E{n}"
        if n == 5:
            item.update(
                parent_checkpoint=checkpoints[3].as_posix(),
                parent_checkpoint_sha256=p.sha(checkpoints[3]),
            )
        entries.append(item)
    d.register_many(entries)


@torch.inference_mode()
def scene(models, pair, device, target, ref=None):
    _, s, col, (o, x) = d.source_pair(pair, device)
    optical = col[:, :, 0]
    enc, dec = models["encoder"], models["decoder"]
    bo, do = enc(o)[:2]
    bs, ds = enc(x)[:2]

    def fuse(b1, d1, b2, d2):
        return models["base_fuse"](b1 + b2), models["detail_fuse"](d1 + d2)

    def output(anchor, features):
        return dec(anchor, *features)[0]

    frozen = fuse(bo, do, bs, ds)
    y = output(o, frozen)
    guard.check_tensor_list({"normal": y}, "normal")
    rgb, y0 = a.compose_rgb_y(d.quantize(y), col)
    if ref is None:
        ctx = (optical, s, paths.stage.base.audit.source_masks(optical, s))
        score = guard.pilot.score(target, y, col, pair, ctx, device)
    else:
        record, src = ref
        if not np.array_equal(rgb, cv2.imread(str(src))):
            raise ValueError("C0 RGB replay mismatch")
        p.atomic_rgb(target, src.read_bytes())
        score = record
    _, zones, refs, _ = p.evidence(optical, s)
    diag = paths.dom.measure(optical, s, y0, zones, refs)
    diag["both_retained"] = (
        int(min(diag["O_retained"], diag["S_retained"]) >= 0.5)
        if None not in (diag["O_retained"], diag["S_retained"])
        else None
    )
    dx = paths.probe(optical, s, zones["opt_private"])
    for dose in paths.DOSES:
        stats = {}
        if dx is not None:
            delta = torch.as_tensor(dx * dose, dtype=o.dtype, device=device)[None, None]
            opt = fuse(*enc(o + delta)[:2], bs, ds)
            sar = fuse(bo, do, *enc(x + delta)[:2])
            normal = a.array(y)
            for key, alt in (
                ("encoded", output(o, opt)),
                ("skip", output(o + delta, frozen)),
                ("optical", output(o + delta, opt)),
                ("sar", output(o, sar)),
            ):
                change = a.array(alt) - normal
                stats[key + "_proj"] = paths.projection(change, dx * dose)
                stats[key + "_gain"] = paths.gain(change, dx * dose)
            stats["interaction"] = (
                stats["optical_proj"] - stats["encoded_proj"] - stats["skip_proj"]
            )
        for name in (
            "encoded_proj",
            "skip_proj",
            "optical_proj",
            "sar_proj",
            "encoded_gain",
            "skip_gain",
            "optical_gain",
            "sar_gain",
            "interaction",
        ):
            diag[f"{name}_{dose}"] = stats.get(name)
    return dict(rgb=p.sha(target), scores=score["scores"], extra=diag)


def summarize(work, ids, records, mass, smoke):
    data, names = archive.summarize(
        work,
        ids,
        ARMS,
        records,
        list(combinations(ARMS, 2)),
        "SPRR 单景接口检查" if smoke else "SPRR E5 S0 输出参数化对照",
    )
    matrix = np.asarray([[(*t[0], *t[1]) for t in data[k]] for k in ARMS], float)
    group = np.array([paths.dom.band(mass[i]) for i in ids])
    rows = []
    report = []
    for label, title in paths.dom.LABELS.items():
        mask = group == label if label != "all" else np.ones(len(ids), bool)
        if not mask.any():
            continue
        report.extend(
            [
                "",
                "## SAR 梯度质量占比 · " + title,
                "",
                "|指标|共同景数|原版|去跳连|Logit|双向|",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for j, name in enumerate((*d.METRICS, *names)):
            values = matrix[:, :, j]
            common = mask & np.isfinite(values).all(0)
            z = values[:, common]
            if name in (
                "O_retained",
                "S_retained",
                "both_retained",
                "O_near",
                "S_near",
                "O_increment",
                "S_increment",
                "S_overshoot",
                "optical_proj_1.0",
                "sar_proj_1.0",
                "encoded_proj_1.0",
                "skip_proj_1.0",
            ):
                report.append(
                    f"|{name}|{common.sum()}|"
                    + "|".join(f"{v.mean():.6f}" if len(v) else "—" for v in z)
                    + "|"
                )
            for ix, k in enumerate(net.ARMS, 1):
                stats = paths.dom.paired(z[0], z[ix])
                rows.append(
                    dict(
                        group=label,
                        metric=name,
                        arm=k,
                        n=stats["n"],
                        baseline=stats["control"],
                        candidate=stats["D3"],
                        delta=stats["delta"],
                        ci_low=stats["ci_low"],
                        ci_high=stats["ci_high"],
                        increases=stats["increases"],
                    )
                )
    a.table(work / "strata.csv", rows)
    with (work / "comparison.md").open("a", encoding="utf8") as f:
        f.write("\n".join(report) + "\n")


def evaluate(device, bundle, smoke):
    root, spec, _, _, _, _, m, ev = bundle
    ids = ev["cohorts"]["dev"][:1] if smoke else ev["cohorts"]["dev"]
    checkpoints = {CONTROL: Path(spec["reference"]["reference"])}
    if not smoke:
        checkpoints.update({k: d.ckpt(root, k, 5) for k in net.ARMS})
    prior = p.read(c.OLD / "plan.json")
    meta = p.read(c.OLD / "run_metadata.json")
    mass = {r["scene"]: float(r["G_s_mass"]) for r in paths.dom.table(b.D0 / "val.csv")}
    plan = dict(
        ids=ids,
        training=a.digest(spec),
        epoch=5,
        smoke=smoke,
        hashes={k: p.sha(v) for k, v in checkpoints.items()},
        reused={CONTROL: (c.OLD / "B0").as_posix()},
        inputs={i: prior["inputs"][i] for i in ids},
        mass={i: mass[i] for i in ids},
        code={
            Path(f).name: p.sha(f)
            for f in (paths.__file__, paths.dom.__file__, archive.__file__, __file__)
        },
    )
    token = a.digest(plan)
    out = (
        Path("tmp") / ("sprr_" + uuid4().hex[:10])
        if smoke
        else OUT / (token[:12] + "_dev64")
    )
    print("Output", out, flush=True)
    if not out.exists():
        work = out.with_name("." + out.name + "-pending")
        save_once(work / "plan.json", plan)
        records = {}
        for k in ARMS:
            models = build(k, device)
            if not smoke or k == CONTROL:
                train.load_model_weights(models, load(root, spec, k, 5))
            for module in models.values():
                module.eval().requires_grad_(False)
            for j, i in enumerate(ids, 1):
                cache = work / k / "cache" / i
                if not cache.exists():
                    pair = p.image_pair(m, i)
                    if [p.sha(f) for f in pair] != plan["inputs"][i]:
                        raise ValueError("Changed scene " + i)
                    ref = (
                        c.archived("C0", i, plan["inputs"][i], meta, prior)
                        if k == CONTROL
                        else None
                    )
                    tmp = p.stage_dir(cache)
                    row = scene(models, pair, device, tmp / "rgb.png", ref)
                    p.write(
                        tmp / "record.json",
                        dict(
                            token=token, arm=k, scene=i, row=row, digest=a.digest(row)
                        ),
                    )
                    tmp.rename(cache)
                saved = p.read(cache / "record.json")
                row = saved["row"]
                if (saved["token"], saved["arm"], saved["scene"], saved["digest"]) != (
                    token,
                    k,
                    i,
                    a.digest(row),
                ):
                    raise ValueError("Cache mismatch")
                archive.export_rgb(work, k, i, row, cache / "rgb.png")
                records[k, i] = row
                if j == 1 or j % 8 == 0:
                    print(k, j, len(ids), flush=True)
            del models
        summarize(work, ids, records, mass, smoke)
        archive.publish(work, out, m, plan, device)
    archive.register(out, plan, checkpoints, "SPRR-S0")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "mode", choices=("check", "smoke", "train", "audit", "evaluate", "all")
    )
    cli.add_argument("--device", required=True, choices=["cuda"])
    cli.add_argument("--metric-profile", required=True, choices=["paper"])
    cli.add_argument("--arm", choices=net.ARMS)
    opt = cli.parse_args()
    if opt.arm and opt.mode not in ("train", "audit"):
        cli.error("--arm only applies to train or audit")
    guard.configure()
    device = d.cuda_device(opt.device)
    bundle = protocol(device)
    root, spec = bundle[:2]
    print(
        root,
        spec["reference"]["device"]["name"],
        "reuse SPRR0 E5; scratch 4x8000 + 1x1024",
        flush=True,
    )
    if opt.mode == "check":
        for arm in ARMS:
            print(
                arm,
                sum(
                    w.numel() for w in build(arm, device)["decoder"].output.parameters()
                ),
            )
        return
    if opt.mode == "smoke":
        print("Smoke only: archived C0 and untrained candidate heads")
        return evaluate(device, bundle, True)
    for k in (opt.arm,) if opt.arm else net.ARMS:
        if opt.mode in ("train", "all"):
            fit(k, device, *bundle)
        state = load(root, spec, k, 5)
        if (
            state["history"] != p.read(root / k / "history.json")
            or p.read(root / "protocol.json") != spec
        ):
            raise ValueError("Training metadata mismatch")
        print("Audit OK", k)
    if opt.mode in ("evaluate", "all"):
        evaluate(device, bundle, False)


if __name__ == "__main__":
    main()
