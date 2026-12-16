"""P6-A mechanism pilot. Shared scratch reconstruction, matched J2/J3 branches."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

import cv2
import numpy as np
import torch
import cddfuse_p6a as net
from run_cddfuse_p5c import (
    a,
    b,
    d,
    p,
    exp,
    train,
    KEYS,
    save_once,
    resume,
    count,
    audit,
)
from run_cddfuse_p5c_screen import LOCK

ROOT = Path("models/cddfuse_p6a_v1")
OUT = Path("test_result/cddfuse_p6a_v1")
N = 1024
STAGES = (("shared", 1), ("shared", 2), ("J2", 3), ("J3", 3))
MODES = (
    "J2",
    "J3",
    "independent",
    "density",
    "permute",
    "shift1",
    "shift2",
    "shift4",
    "foreign",
    "one_step",
)


def build(device):
    models = train.build_models(device, "old_baseline")
    models["encoder"] = net.JointEncoder(models["encoder"]).to(device)
    models["detail_fuse"] = net.readout().to(device)
    return models


def protocol(device):
    args = d.control.control_args()
    args.epochs = 3
    args.phase1_epochs = 2
    if (
        args.init_checkpoint.lower() != "none"
        or args.resume
        or args.seed != 42
        or args.accumulation_steps != 8
        or not args.amp
        or args.max_train_batches
    ):
        raise ValueError("Expected scratch AMP training")
    if p.sha(p.MANIFEST) != p.SPLIT_SHA:
        raise ValueError("Changed split")
    pairs, m = d.manifest_pairs(p.DATA, p.MANIFEST)
    old = p.read(LOCK)
    if a.digest(old)[:12] != "174ca054551b":
        raise ValueError("Changed P5-C plan")
    exclude = set(old["excluded"]).union(*old["cohorts"].values())
    pool = sorted(set(map(str, m["splits"]["val"])) - exclude, key=int)
    if len(pool) != 143 or len(pairs["train"]) != 8000:
        raise ValueError("Unexpected cohorts")
    rng = np.random.default_rng(20261219)
    val = rng.choice(pool, 128, replace=False).tolist()
    subset = [pairs["train"][i] for i in rng.choice(8000, N, replace=False)]
    files = [
        __file__,
        net.__file__,
        a.__file__,
        b.__file__,
        d.__file__,
        exp.__file__,
        exp.exp.__file__,
        audit.__file__,
        d.control.__file__,
        d.full.__file__,
        d.probe.__file__,
        p.__file__,
        train.__file__,
        "net.py",
        "cddfuse_lwpd_amp.py",
        "utils/dataset_os.py",
        "utils/loss.py",
        "utils/Evaluator.py",
        "run_dcfd_frozen.py",
        "diagnose_lwpd_e2_gate_causality.py",
        "run_e2_aspr_pilot.py",
        "run_cddfuse_p5c.py",
    ]
    spec = dict(
        training=json.loads(json.dumps(vars(args), default=str)),
        device=d.device_identity(device),
        code={Path(f).name: p.sha(f) for f in files},
        train_ids=[pair[0].stem for pair in subset],
        seed=20261219,
        dev=val[:64],
        pilot=val[:16],
        confirm=val[64:],
        parent=p.SPLIT_SHA,
        split_lock=p.sha(LOCK),
        schedule=[list(s) for s in STAGES],
        loss="R5",
        numpy=np.__version__,
        opencv=cv2.__version__,
    )
    return args, subset, m, spec


def forward_loss(models, loss, o, s, mask, phase, args):
    enc = models["encoder"]
    xo, xs = enc.trunk(o), enc.trunk(s)
    bo, bs = enc.base(xo), enc.base(xs)
    do = enc.detail_single(xo, 0)
    ds = enc.detail_single(xs, 1, mask)
    decomp = d.fp32_cc(do, ds).square() / (1.01 + d.fp32_cc(bo, bs))
    dec = models["decoder"]
    if phase == 1:
        yo, ys = dec(o, bo, do)[0], dec(s, bs, ds)[0]
        lo, ls = loss.reconstruction(o, yo), loss.reconstruction(s, ys, mask)
        grad = loss.optical_gradient(o, yo)
        total = lo + ls + args.gradient_weight * grad
        stats = dict(optical_recon=lo, sar_recon=ls, gradient=grad)
    else:
        if args.run_name not in ("J2", "J3"):
            raise ValueError("Unknown phase II arm")
        codes = (do, ds) if args.run_name == "J2" else enc.detail_pair(xo, xs, mask)[0]
        fused = net.fuse_detail(models["detail_fuse"], codes)
        y = dec(o, models["base_fuse"](bo + bs), fused)[0]
        total, intensity, grad = loss.fusion_old(
            o, s, y, mask, args.stage2_gradient_weight
        )
        stats = dict(fusion=total, intensity=intensity, gradient=grad)
    return total + args.decomp_weight * decomp, dict(**stats, decomp=decomp)


def code_stats(codes, mask):
    result = {}
    active = []
    strong = []
    for name, code in zip(("o", "s"), codes):
        c, v = code.chunk(2, 1)
        for key, x in ((name + "_common", c), (name + "_private", v)):
            flat = (x * mask).flatten(2)[0]
            eig = torch.linalg.eigvalsh(flat @ flat.T).clamp_min(0)
            power = eig.sum()
            result[key + "_energy"] = float(
                power / (mask.sum() * x.size(1)).clamp_min(1)
            )
            result[key + "_rank"] = float(
                power.square() / eig.square().sum().clamp_min(1e-20)
            )
            result[key + "_density"] = float(
                ((x != 0) * mask).sum() / (mask.sum() * x.size(1)).clamp_min(1)
            )
        active.append(c != 0)
        # A group threshold often gives equal nonzero support by construction.
        # Also measure agreement among responses above each source's own RMS.
        strong.append(c.abs() > result[name + "_common_energy"] ** 0.5)
    u, v = active
    for k, h in [("both", u & v), ("only_o", u & ~v), ("only_s", ~u & v)]:
        result[k] = float((h * mask).sum() / (mask.sum() * u.size(1)).clamp_min(1))
    left, right = strong
    result["strong_iou"] = float(
        ((left & right) * mask).sum() / ((left | right) * mask).sum().clamp_min(1)
    )
    return result


@torch.inference_mode()
def monitor(models, m, arm, device):
    _, _, _, (o, s) = d.source_pair(p.image_pair(m, "4666"), device)
    enc = models["encoder"]
    was = enc.training
    enc.eval()
    try:
        mask = (s > 0).float()
        codes = enc.detail_pair(
            enc.trunk(o), enc.trunk(s), mask, "joint" if arm == "J3" else "independent"
        )[0]
        return dict(tau=float(enc.log_tau.exp()), **code_stats(codes, mask))
    finally:
        enc.train(was)


def load(root, arm, e, token):
    state = d.load_state(d.ckpt(root, arm, e))
    if (state["token"], state["arm"], state["epoch"] + 1) != (token, arm, e):
        raise ValueError("Wrong checkpoint")
    if e == 3 and state["shared_sha"] != p.sha(d.ckpt(root, "shared", 2)):
        raise ValueError("Mismatched parent")
    return state


def entry(group, arm, phase, path, manifest, folder, metadata, raw, n):
    return dict(
        id=group + "-" + arm,
        comparable_group=group,
        task="training" if phase == "train" else "diagnostic",
        status="training_complete" if phase == "train" else "validation_complete",
        dataset="QXS-SAROPT",
        split=phase,
        method="P6A " + arm,
        offset=0,
        sample_count=n,
        checkpoint=path.as_posix(),
        checkpoint_sha256=p.sha(path),
        split_manifest=manifest.as_posix(),
        split_manifest_sha256=p.sha(manifest),
        result_dir=folder.as_posix(),
        metadata_path=metadata.as_posix(),
        raw_metrics=raw.as_posix(),
        metrics={},
    )


def fit(root, args, pairs, m, spec, device):
    token = a.digest(spec)
    save_once(root / "protocol.json", spec)
    manifest = root / "train_split.json"
    save_once(manifest, selected(m, "train", spec["train_ids"]))
    for arm, e in STAGES:
        path = d.ckpt(root, arm, e)
        args.run_name = arm
        args.output_dir = root
        if not path.exists():
            train.seed_everything(42)
            loader, gen = d.make_loader(pairs, args)
            models = build(device)
            opts = train.make_optimizers(models, args)
            sched = train.make_schedulers(opts, args)
            scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)
            phase = 1 if e <= 2 else 2
            history = []
            if e > 1:
                saved = load(root, "shared", e - 1, token)
                resume(saved, models, opts, sched, scaler, gen)
                history = saved["history"]
            if phase == 2:
                train.seed_everything(42)
                gen.manual_seed(42)
            loss = (d.FP32Losses() if phase == 1 else exp.exp.AblationLoss("R5")).to(
                device
            )
            print("P6-A", arm, e, flush=True)
            torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter()
            with patch.object(train, "forward_loss", forward_loss):
                stats = d.full.full_image_epoch(
                    models, loss, loader, device, phase, args, opts, scaler
                )
            torch.cuda.synchronize(device)
            stats.update(
                seconds=perf_counter() - start,
                peak_mib=torch.cuda.max_memory_allocated(device) / 2**20,
                skipped=N // 8 - stats["optimizer_steps"],
            )
            if phase == 2:
                if loss.count != N:
                    raise RuntimeError("R5 supervision incomplete")
                stats.update({k: float(v / N) for k, v in loss.stats.items()})
            if (
                not stats["optimizer_steps"]
                or not np.isfinite(list(stats.values())).all()
            ):
                raise ArithmeticError("Unstable pilot")
            for key in train.active_names(models, phase):
                sched[key].step()
                for g in opts[key].param_groups:
                    g["lr"] = max(g["lr"], args.min_lr)
            history.append(
                dict(
                    epoch=e,
                    arm=arm,
                    probe4666=monitor(models, m, arm, device),
                    **{k: float(v) for k, v in stats.items()},
                )
            )
            state = dict(
                token=token,
                arm=arm,
                epoch=e - 1,
                args=vars(args),
                rng=d.capture(gen),
                history=history,
                shared_sha=p.sha(d.ckpt(root, "shared", 2)) if phase == 2 else None,
                **{key: models[name].state_dict() for name, key in KEYS.items()},
                optimizers={k: v.state_dict() for k, v in opts.items()},
                schedulers={k: v.state_dict() for k, v in sched.items()},
                scaler=scaler.state_dict(),
            )
            d.snapshot(path, state)
            del state, models, opts, sched, loss
        saved = load(root, arm, e, token)
        raw = path.parent / f"history_e{e}.json"
        save_once(raw, saved["history"])
        d.register_many(
            [
                entry(
                    f"QXS-P6A-{token[:12]}-TRAIN-E{e}",
                    arm,
                    "train",
                    path,
                    manifest,
                    path.parent,
                    root / "protocol.json",
                    raw,
                    N,
                )
            ]
        )
        print("Ready", path, flush=True)


def selected(m, key, ids):
    splits = dict(train=[], val=[], test=[])
    splits[key] = ids
    return dict(
        dataset="QXS-SAROPT",
        optical_dir=m["optical_dir"],
        sar_dir=m["sar_dir"],
        source_manifest_sha256=p.SPLIT_SHA,
        splits=splits,
    )


def score(path, y, col, pair, source, device):
    rgb, expected = a.compose_rgb_y(d.quantize(y), col)
    p.atomic_rgb(path, cv2.imencode(".png", rgb)[1].tobytes())
    vec = p.score_one(path, pair, hashlib.sha256(expected.tobytes()).hexdigest())[0]
    saved = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2YCrCb)[:, :, 0]
    o, s, ctx = source
    raw = dict(zip(d.METRICS, vec))
    diag = audit.diagnose(o, s, saved, ctx, raw, device)
    extra = {k: v for k, v in diag.items() if k not in raw}
    return dict(
        rgb=p.sha(path),
        scores=b.clean(vec),
        extra=dict(zip(extra, b.clean(extra.values()))),
    )


def predict(models, arm, o, s):
    """Direct deployment graph; no training-only reconstruction or interventions."""
    if arm not in ("J2", "J3"):
        raise ValueError(arm)
    enc = models["encoder"]
    xo, xs = enc.trunk(o), enc.trunk(s)
    base = models["base_fuse"](enc.base(xo) + enc.base(xs))
    codes = enc.detail_pair(
        xo, xs, (s > 0).float(), "joint" if arm == "J3" else "independent"
    )[0]
    return models["decoder"](o, base, net.fuse_detail(models["detail_fuse"], codes))[0]


@torch.inference_mode()
def scene(models, arm, m, i, other, device, folder):
    pair = p.image_pair(m, i)
    _, s, col, (o, x) = d.source_pair(pair, device)
    src = (col[:, :, 0], s, audit.source_masks(col[:, :, 0], s))
    mask = (x > 0).float()
    enc = models["encoder"]
    xo, xs = enc.trunk(o), enc.trunk(x)
    base = models["base_fuse"](enc.base(xo) + enc.base(xs))

    def decode(codes):
        return models["decoder"](
            o, base, net.fuse_detail(models["detail_fuse"], codes)
        )[0]

    prepared = enc.prepare((xo, xs), (torch.ones_like(mask), mask))
    codes, trace = enc.solve(
        prepared, "joint" if arm == "J3" else "independent", keep_trace=True
    )
    original = decode(codes)
    torch.testing.assert_close(predict(models, arm, o, x), original, atol=1e-6, rtol=0)
    layout, private = a.layout(col[:, :, 0], s)
    trials = []
    for tag, sp, dx, roi in b.perturb(x, a.probes(s, layout, private)):
        diff = a.array(predict(models, arm, o, sp) - original)
        energy = (dx**2).sum()
        trials.append(
            dict(
                scene=i,
                arm=arm,
                **tag,
                gain=float(np.sqrt((diff**2).sum() / energy)),
                proj=float((diff * dx).sum() / energy),
                outside=float(np.sqrt((diff[~roi] ** 2).sum() / energy)),
            )
        )
    result = {}
    if arm == "J3" and other != i:
        _, _, _, (fo, fs) = d.source_pair(p.image_pair(m, other), device)
        foreign = enc.detail_pair(
            enc.trunk(fo), enc.trunk(fs), (fs > 0).float(), keep_trace=True
        )[1]
    else:
        foreign = None
    for mode in [arm] if arm == "J2" else MODES[1:]:
        if mode == arm:
            test, y = codes, original
        else:
            if mode == "foreign" and foreign is None:
                continue
            test = enc.solve(
                prepared,
                "joint" if mode == "one_step" else mode,
                steps=1 if mode == "one_step" else 2,
                reference=foreign if mode == "foreign" else trace,
            )[0]
            y = decode(test)
        r = score(folder / (mode + ".png"), y, col, pair, src, device)
        metrics = code_stats(test, mask)
        metrics["change_dn"] = float((y - original).square().mean().sqrt() * 255)
        metrics["private_change"] = float(
            sum(
                (u[:, 32:] - v[:, 32:]).square().mean() for u, v in zip(codes, test)
            ).sqrt()
        )
        metrics["tau"] = float(enc.log_tau.exp())
        r["stats"] = metrics
        result[mode] = r
    result[arm].update(layout=layout, trials=trials)
    return result


def summarize(work, ids, modes, records):
    trials = [t for i in ids for arm in ("J2", "J3") for t in records[i, arm]["trials"]]
    a.table(work / "trials.csv", trials)
    probe_rows = []
    for kind in b.PROBES:
        for scale in (1.0, 0.5):
            for metric in ("gain", "proj", "outside"):
                paired = []
                for i in ids:
                    values = [
                        [
                            t[metric]
                            for t in records[i, arm]["trials"]
                            if t["kind"] == kind and t["scale"] == scale
                        ]
                        for arm in ("J2", "J3")
                    ]
                    if all(values):
                        paired.append([np.mean(z) for z in values])
                if not paired:
                    continue
                x, y = np.asarray(paired).T
                n = len(x)
                delta = y - x
                lo, hi = (
                    np.quantile(
                        delta[
                            np.random.default_rng(42).integers(n, size=(2000, n))
                        ].mean(1),
                        [0.025, 0.975],
                    )
                    if n > 1
                    else (None, None)
                )
                probe_rows.append(
                    dict(
                        kind=kind,
                        scale=scale,
                        metric=metric,
                        n=n,
                        J2=x.mean(),
                        J3=y.mean(),
                        delta=delta.mean(),
                        ci_low=lo,
                        ci_high=hi,
                    )
                )
    a.table(work / "probe_summary.csv", probe_rows)
    data = {k: [] for k in modes}
    stats = []
    names = tuple(records[ids[0], "J2"]["extra"])
    for k in modes:
        for i in ids:
            row = records[i, k]
            data[k].append((row["scores"], [row["extra"][n] for n in names], ()))
            stats.append(dict(scene=i, mode=k, **row["stats"]))
    a.table(work / "mechanism.csv", stats)
    a.table(
        work / "mechanism_mean.csv",
        [
            dict(
                mode=k,
                **{
                    name: float(np.mean([records[i, k]["stats"][name] for i in ids]))
                    for name in records[ids[0], k]["stats"]
                },
            )
            for k in modes
        ],
    )
    pairs = [(k, "J3") for k in modes if k != "J3"]
    scores = d.summarize(
        work, ids, data, pairs, diagnostic_fields=(), source_metrics=names
    )
    p.write(work / "registry_metrics.json", scores)


def evaluate(root, m, spec, device, smoke=False):
    ids = ["4666"] if smoke else spec["pilot"]
    modes = [k for k in MODES if not smoke or k != "foreign"]
    paths = {arm: d.ckpt(root, arm, 3) for arm in ("J2", "J3")}
    hashes = {} if smoke else {k: p.sha(v) for k, v in paths.items()}
    source = {i: [p.sha(f) for f in p.image_pair(m, i)] for i in ids}
    plan = dict(
        training=a.digest(spec),
        ids=ids,
        inputs=source,
        modes=modes,
        hashes=hashes,
        smoke=smoke,
    )
    token = a.digest(plan)
    out = OUT / ("smoke_" + uuid4().hex if smoke else token[:12] + "_dev16")
    print("Output", out, flush=True)
    if not out.exists():
        work = out.with_name("." + out.name + "-pending")
        save_once(work / "plan.json", plan)
        rows = {}
        for arm in paths:
            train.seed_everything(42)
            models = build(device)
            if not smoke:
                train.load_model_weights(models, load(root, arm, 3, plan["training"]))
            for model in models.values():
                model.eval().requires_grad_(False)
            for j, i in enumerate(ids):
                other = ids[(j + 1) % len(ids)]
                folder = work / "cache" / arm / i
                if not folder.exists():
                    tmp = p.stage_dir(folder)
                    for key in (i, other):
                        if [p.sha(f) for f in p.image_pair(m, key)] != source[key]:
                            raise ValueError("Source changed")
                    data = scene(models, arm, m, i, other, device, tmp)
                    p.write(
                        tmp / "record.json",
                        dict(scene=i, other=other, token=token, arm=arm, data=data),
                    )
                    tmp.rename(folder)
                rec = p.read(folder / "record.json")
                if (rec["token"], rec["arm"], rec["scene"], rec["other"]) != (
                    token,
                    arm,
                    i,
                    other,
                ):
                    raise ValueError("Cache mismatch")
                for k, r in rec["data"].items():
                    path = work / k / "rgb" / (i + ".png")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    if not path.exists():
                        p.atomic_rgb(path, (folder / (k + ".png")).read_bytes())
                    if p.sha(path) != r["rgb"]:
                        raise ValueError("RGB changed")
                    rows[i, k] = r
                print(arm, j + 1, i, flush=True)
        summarize(work, ids, modes, rows)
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
                checkpoint_hashes=hashes,
                device=d.device_identity(device),
                metric_profile="paper",
                output_policy="saved_rgb_uint8_then_y",
                epoch=None if smoke else 3,
                params=count(models),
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
        p.sha(out / n) != h for n, h in meta["artifacts"].items()
    ):
        raise ValueError("Result changed")
    entries = []
    scores = out / "registry_metrics.json"
    for mode, values in p.read(scores).items():
        path = paths["J2" if mode == "J2" else "J3"]
        item = entry(
            "QXS-P6A-" + token[:12] + "-DEV16",
            mode,
            "val",
            path,
            out / "selected_split_manifest.json",
            out / mode,
            metadata,
            out / mode / "metrics.csv",
            len(ids),
        )
        item.update(
            metrics=values,
            metric_profile="paper",
            output_policy="saved_rgb_uint8_then_y",
            metric_source=dict(
                type="json_paths",
                path=scores.as_posix(),
                paths={n: [mode, n] for n in values},
            ),
        )
        entries.append(item)
    d.register_many(entries)
    print("OK", out, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["check", "smoke", "train", "evaluate", "all"])
    parser.add_argument("--device", choices=["cuda"], required=True)
    parser.add_argument("--metric-profile", choices=["paper"], required=True)
    cli = parser.parse_args()
    cv2.setNumThreads(1)
    device = d.cuda_device(cli.device)
    args, pairs, m, spec = protocol(device)
    root = ROOT / a.digest(spec)[:12]
    print(
        root,
        d.device_identity(device)["name"],
        count(build(device)),
        "parameters",
        flush=True,
    )
    if cli.mode == "check":
        return
    if cli.mode == "smoke":
        return evaluate(root, m, spec, device, True)
    if cli.mode in ("train", "all"):
        fit(root, args, pairs, m, spec, device)
    if cli.mode in ("evaluate", "all"):
        if p.read(root / "protocol.json") != spec:
            raise ValueError("Pilot changed")
        evaluate(root, m, spec, device)


if __name__ == "__main__":
    main()
