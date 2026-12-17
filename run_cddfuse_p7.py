"""P7 scratch pilot, locked P6 sample lists and original S0 image supervision."""

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import torch

import cddfuse_p7 as net
import run_cddfuse_p6a as pilot
import run_cddfuse_p6a2 as checks
from run_cddfuse_p6a import a, audit, d, p, save_once, train
from cddfuse_p7 import ARMS

ROOT = Path("models/cddfuse_p7_v1")
OUT = Path("test_result/cddfuse_p7_v1")
EPOCHS = (1, 2, 3)


def protocol(device):
    cfg, pairs, m, spec = pilot.protocol(device)
    cfg.amp = False
    cfg.decomp_weight = 0.0
    cfg.variant = "P7"
    cfg.output_dir = ROOT
    cfg.run_name = "P7"
    if (
        len(pairs) != 1024
        or cfg.invalid_threshold != 0
        or cfg.stage2_gradient_weight != 10
    ):
        raise ValueError("Unexpected training protocol")
    spec.update(
        training=json.loads(json.dumps(vars(cfg), default=str)),
        loss="single-source then S0, no cc",
        schedule=[[k, e] for k in ARMS for e in EPOCHS],
        precision="FP32",
        optimizer="Adam",
    )
    for f in (__file__, net.__file__, checks.__file__):
        spec["code"][Path(f).name] = p.sha(f)
    return cfg, pairs, m, spec


def objective(model, loss, o, s, mask, phase, cfg):
    if phase == 1:
        yo = model(o, s, mask, source="optical")
        ys = model(o, s, mask, source="sar")
        lo = loss.reconstruction(o, yo)
        ls = loss.reconstruction(s, ys, mask)
        g = loss.optical_gradient(o, yo)
        return lo + ls + cfg.gradient_weight * g, dict(optical=lo, sar=ls, gradient=g)
    if phase != 2:
        raise ValueError(phase)
    total, i, g = loss.fusion_old(
        o, s, model(o, s, mask), mask, cfg.stage2_gradient_weight
    )
    return total, dict(intensity=i, gradient=g)


def epoch(model, loader, opt, device, cfg, e):
    model.train()
    loss = d.FP32Losses().to(device)
    modules = dict(model.named_children())
    sums = {}
    order = []
    digest = hashlib.sha256()
    norms, changes = [], []
    torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    opt.zero_grad(set_to_none=True)
    for j, (o, s, mask, ids) in enumerate(loader, 1):
        order.append(str(ids[0]))
        for x in (o, s, mask):
            digest.update(x.numpy().tobytes())
        batch = [
            x.to(device, dtype=torch.float32, non_blocking=True) for x in (o, s, mask)
        ]
        total, parts = objective(model, loss, *batch, 1 if e <= 2 else 2, cfg)
        checks.check_tensor_list(dict(total=total, **parts), f"E{e} {ids}")
        for key, value in dict(total=total, **parts).items():
            sums[key] = sums.get(key, 0.0) + float(value.detach())
        (total / cfg.accumulation_steps).backward()
        if j % cfg.accumulation_steps == 0:
            checks.gradients(modules, modules)
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg.clip_grad, error_if_nonfinite=True
            )
            norms.append(float(norm))
            before = checks.snapshot_params(modules, modules)
            opt.step()
            changes.append(checks.updates(modules, before))
            opt.zero_grad(set_to_none=True)
            if j % 128 == 0:
                print("E", e, j, "loss", sums["total"] / j, flush=True)
    if len(order) != 1024 or len(norms) != 128 or min(norms) <= 0:
        raise RuntimeError("Incomplete epoch or zero gradient")
    return dict(
        epoch=e,
        order=a.digest(order),
        inputs=digest.hexdigest(),
        steps=len(norms),
        mean={k: v / len(order) for k, v in sums.items()},
        grad_min=min(norms),
        grad_max=max(norms),
        update_min={k: min(row[k] for row in changes) for k in modules},
        seconds=perf_counter() - start,
        peak_mib=torch.cuda.max_memory_allocated(device) / 2**20,
    )


def checkpoint(root, arm, e):
    return root / arm / f"epoch_{e}.pth"


def read_state(path, token, arm, e, parent):
    state = d.load_state(path)
    if (state["token"], state["arm"], state["epoch"], state["parent"]) != (
        token,
        arm,
        e,
        parent,
    ):
        raise ValueError(f"Checkpoint mismatch: {path}")
    row = state["stats"]
    if (
        row["steps"] != 128
        or row["epoch"] != e
        or not all(
            np.isfinite(x) and x > 0
            for x in [row["grad_min"], *row["update_min"].values()]
        )
    ):
        raise ValueError(f"Invalid updates: {path}")
    return state


def entry(group, arm, *args):
    item = pilot.entry("QXS-P7-" + group, arm, *args)
    item["method"] = "P7 " + arm
    return item


def fit(root, cfg, pairs, m, spec, device, *, audit_only=False):
    token = a.digest(spec)
    manifest = root / "train_split.json"
    if not audit_only:
        save_once(root / "protocol.json", spec)
        save_once(manifest, pilot.selected(m, "train", spec["train_ids"]))
    matched = {}
    paths = {}
    for arm in ARMS:
        train.seed_everything(cfg.seed)
        model = net.P7(arm).to(device)
        loader, gen = d.make_loader(pairs, cfg)
        opt = torch.optim.Adam(
            model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )
        sched = train.make_schedulers({"net": opt}, cfg)["net"]
        parent = None
        for e in EPOCHS:
            path = checkpoint(root, arm, e)
            if not path.exists() and not audit_only:
                print("Training", arm, e, flush=True)
                # Equal augmentation stream even when readout parameter counts differ.
                train.seed_everything(cfg.seed + e)
                row = epoch(model, loader, opt, device, cfg, e)
                sched.step()
                d.snapshot(
                    path,
                    dict(
                        token=token,
                        arm=arm,
                        epoch=e,
                        parent=parent,
                        model=model.state_dict(),
                        optimizer=opt.state_dict(),
                        scheduler=sched.state_dict(),
                        rng=d.capture(gen),
                        stats=row,
                    ),
                )
            state = read_state(path, token, arm, e, parent)
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["optimizer"])
            sched.load_state_dict(state["scheduler"])
            d.restore(state["rng"], gen)
            row = state["stats"]
            key = (row["order"], row["inputs"])
            if matched.setdefault(e, key) != key:
                raise ValueError("Unmatched scene order or augmentation")
            parent = p.sha(path)
            raw = path.parent / f"history_e{e}.json"
            if not audit_only:
                save_once(raw, row)
                d.register_many(
                    [
                        entry(
                            f"{token[:12]}-TRAIN-E{e}",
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
            elif p.read(raw) != row:
                raise ValueError("History mismatch")
            print("Verified", path, flush=True)
            paths[arm] = path
    return paths


@torch.inference_mode()
def scene(model, m, i, device, folder):
    pair = p.image_pair(m, i)
    _, sar, col, (o, s) = d.source_pair(pair, device)
    mask = (s > 0).float()
    y = model(o, s, mask)
    if not torch.isfinite(y).all() or y.min() < -1e-6 or y.max() > 1.000001:
        raise FloatingPointError("Invalid output")
    src = (col[:, :, 0], sar, audit.source_masks(col[:, :, 0], sar))
    record = pilot.score(folder / "rgb.png", y, col, pair, src, device)
    diag = {}
    for dy, dx in ((0, 1), (1, 0), (1, 1)):
        shifted = model(*(x.roll((dy, dx), (-2, -1)) for x in (o, s, mask)))
        diff = shifted.roll((-dy, -dx), (-2, -1)) - y
        diag[f"phase_{dy}{dx}_mae"] = float(diff[..., 8:-8, 8:-8].abs().mean() * 255)
    diag["geometry_mae"] = float(
        (model(o, s, mask, geometry_shift=(0, 2)) - y).abs().mean() * 255
    )
    for dim in (-1, -2):
        gap = y.diff(dim=dim).abs().transpose(dim, -1)
        diag["seam_x" if dim == -1 else "seam_y"] = float(
            (gap[..., 1::2].mean() - gap[..., ::2].mean()) * 255
        )
    checks.check_tensor_list(
        {"diagnostics": torch.tensor(list(diag.values()))}, "diagnostics"
    )
    layout, private = a.layout(col[:, :, 0], sar)
    trials = []
    for tag, sp, dx, roi in pilot.b.perturb(s, a.probes(sar, layout, private)):
        response = a.array(model(o, sp, mask) - y)
        energy = float((dx**2).sum())
        if energy <= 0 or not np.isfinite(response).all():
            raise FloatingPointError(f"Invalid probe: {i} {tag}")
        trials.append(
            dict(
                **tag,
                gain=float(np.linalg.norm(response) / np.sqrt(energy)),
                projection=float((response * dx).sum() / energy),
                outside=float(np.linalg.norm(response[~roi]) / np.sqrt(energy)),
            )
        )
    return dict(record, diagnostics=diag, trials=trials)


def evaluate(paths, m, spec, device, smoke=False):
    ids = ["4666"] if smoke else spec["pilot"]
    hashes = {} if smoke else {k: p.sha(paths[k]) for k in ARMS}
    plan = dict(
        training=a.digest(spec),
        ids=ids,
        hashes=hashes,
        smoke=smoke,
        inputs={i: [p.sha(f) for f in p.image_pair(m, i)] for i in ids},
    )
    token = a.digest(plan)
    out = (
        Path("tmp") / ("p7_smoke_" + uuid4().hex[:10])
        if smoke
        else OUT / (token[:12] + "_dev16")
    )
    print("Output", out, flush=True)
    if not out.exists():
        work = out.with_name("." + out.name + "-pending")
        save_once(work / "plan.json", plan)
        data, params = {}, {}
        stats, trials = [], []
        for arm in ARMS:
            train.seed_everything(42)
            model = net.P7(arm).to(device).eval()
            params[arm] = sum(x.numel() for x in model.parameters())
            if not smoke:
                model.load_state_dict(d.load_state(paths[arm])["model"])
            data[arm] = []
            for i in ids:
                folder = work / "cache" / arm / i
                if not folder.exists():
                    tmp = p.stage_dir(folder)
                    if [p.sha(f) for f in p.image_pair(m, i)] != plan["inputs"][i]:
                        raise ValueError("Input changed")
                    rec = scene(model, m, i, device, tmp)
                    p.write(
                        tmp / "record.json",
                        dict(token=token, arm=arm, scene=i, data=rec),
                    )
                    tmp.rename(folder)
                saved = p.read(folder / "record.json")
                if (saved["token"], saved["arm"], saved["scene"]) != (token, arm, i):
                    raise ValueError("Cache mismatch")
                r = saved["data"]
                target = work / arm / "rgb" / (i + ".png")
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    p.atomic_rgb(target, (folder / "rgb.png").read_bytes())
                if p.sha(target) != r["rgb"]:
                    raise ValueError("RGB changed")
                names = tuple(r["extra"])
                data[arm].append((r["scores"], list(r["extra"].values()), ()))
                stats.append(dict(arm=arm, scene=i, **r["diagnostics"]))
                trials.extend(dict(arm=arm, scene=i, **t) for t in r["trials"])
                print(arm, i, flush=True)
        a.table(work / "mechanism.csv", stats)
        if trials:
            a.table(work / "trials.csv", trials)
        scores = d.summarize(
            work,
            ids,
            data,
            list(combinations(ARMS, 2)),
            diagnostic_fields=(),
            source_metrics=names,
        )
        p.write(work / "registry_metrics.json", scores)
        manifest = work / "selected_split_manifest.json"
        p.write(manifest, pilot.selected(m, "val", ids))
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
                checkpoint_hashes=hashes,
                metric_profile="paper",
                output_policy="saved_rgb_uint8_then_y",
                params=params,
                device=d.device_identity(device),
                epoch=None if smoke else 3,
                manifest_sha256=p.sha(manifest),
                artifacts=artifacts,
            ),
        )
        work.rename(out)
    metadata = out / "run_metadata.json"
    meta = p.read(metadata)
    if meta["protocol"] != token or any(
        p.sha(out / n) != h for n, h in meta["artifacts"].items()
    ):
        raise ValueError("Result changed")
    if smoke:
        return
    scores = out / "registry_metrics.json"
    entries = []
    for arm, values in p.read(scores).items():
        item = entry(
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
        item.update(
            metrics=values,
            metric_profile="paper",
            output_policy="saved_rgb_uint8_then_y",
            metric_source=dict(
                type="json_paths",
                path=scores.as_posix(),
                paths={n: [arm, n] for n in values},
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
    cfg, pairs, m, spec = protocol(device)
    root = ROOT / a.digest(spec)[:12]
    print(
        root,
        spec["device"]["name"],
        "FP32",
        len(pairs),
        "dev",
        len(spec["pilot"]),
        flush=True,
    )
    for arm in ARMS:
        print(arm, sum(w.numel() for w in net.P7(arm).parameters()))
    if args.mode == "check":
        return
    if args.mode == "smoke":
        return evaluate({}, m, spec, device, True)
    paths = fit(
        root, cfg, pairs, m, spec, device, audit_only=args.mode in ("audit", "evaluate")
    )
    if args.mode in ("all", "evaluate"):
        evaluate(paths, m, spec, device)


if __name__ == "__main__":
    main()
