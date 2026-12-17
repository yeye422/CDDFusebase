"""P6-D1-B. Original E4, phase-II-only direction x output gradient norm ablation."""

import argparse
import csv
import hashlib
from copy import copy
from pathlib import Path
from time import perf_counter
from uuid import uuid4
import numpy as np
import torch
import cddfuse_p6d1_targets as targets
import run_cddfuse_p6a2 as guard
import run_cddfuse_p5c as base
from run_cddfuse_p6d1a import P6, D0
from run_cddfuse_p6a import a, d, p, train, KEYS, save_once, selected

ARMS = ("B0", "B1", "B2", "B3")
# (structure loss direction, reference norm) at the same current output
DESIGN = dict(B0=["S0", "S0"], B1=["S3", "S3"], B2=["S0", "S3"], B3=["S3", "S0"])
PAIRS = [
    ("B0", "B1"),
    ("B2", "B1"),
    ("B0", "B3"),
    ("B0", "B2"),
    ("B3", "B1"),
    ("B2", "B3"),
]
ROOT = Path("models/cddfuse_p6d1b_v1")
OUT = Path("test_result/cddfuse_p6d1b_v1")


def protocol(device):
    args = d.control.control_args()
    args.amp = False
    args.init_checkpoint = d.E4.as_posix()
    if (
        args.variant,
        args.phase1_epochs,
        args.seed,
        args.accumulation_steps,
        args.batch_size,
        args.decomp_weight,
        args.stage2_gradient_weight,
    ) != ("old_baseline", 4, 42, 8, 1, 2, 10):
        raise ValueError("Training recipe drift")
    parent = p.read(P6)
    if (
        a.digest(parent)[:12] != "000e57b2d26c"
        or p.sha(p.MANIFEST) != p.SPLIT_SHA
        or p.sha(d.E4) != d.E4_SHA
    ):
        raise ValueError("Expected archived E4 and P6 cohorts")
    m = p.read(p.MANIFEST)
    d.validate_manifest_splits(m)
    ids = parent["train_ids"]
    val = parent["dev"] + parent["confirm"]
    if (
        len(ids) != len(set(ids))
        or len(ids) != 1024
        or not set(ids) <= set(m["splits"]["train"])
        or len(set(val)) != 128
        or not set(val) <= set(m["splits"]["val"])
    ):
        raise ValueError("Invalid splits")
    # D0 strata are diagnostic only. No training or selection on test data.
    source = p.read(D0 / "run_metadata.json")
    tables = {}
    for split in ("train", "val"):
        path = D0 / (split + ".csv")
        if p.sha(path) != source["artifacts"][path.name]:
            raise ValueError("D0 changed")
        with path.open(encoding="utf-8-sig") as f:
            tables[split] = {
                r["scene"]: [float(r[k]) for k in ("G_s_mass", "target_incompatible")]
                for r in csv.DictReader(f)
            }
    med = np.median(list(tables["train"].values()), axis=0)
    strata = {
        i: "".join("H" if x >= t else "L" for x, t in zip(tables["val"][i], med))
        for i in val
    }
    files = [
        __file__,
        targets.__file__,
        guard.__file__,
        guard.pilot.__file__,
        d.__file__,
        d.full.__file__,
        d.control.__file__,
        p.__file__,
        train.__file__,
        "net.py",
        "utils/dataset_os.py",
        "utils/loss.py",
        "cddfuse_lwpd_amp.py",
    ]
    import json

    spec = dict(
        train_ids=ids,
        design=DESIGN,
        init=d.E4.as_posix(),
        init_sha=d.E4_SHA,
        manifest=p.SPLIT_SHA,
        recipe=json.loads(json.dumps(vars(args), default=str)),
        device=d.device_identity(device),
        numpy=np.__version__,
        code={Path(f).name: p.sha(f) for f in files},
    )
    ev = dict(
        training=a.digest(spec),
        cohorts={k: parent[k] for k in ("dev", "confirm")},
        strata=strata,
        medians=med.tolist(),
        profile="paper",
        policy="saved_rgb_uint8_then_y",
        code={
            f: p.sha(f)
            for f in [
                "run_cddfuse_p5c.py",
                "audit_cddfuse_sources.py",
                "run_e2_aspr_pilot.py",
                "run_cddfuse_paths_p5a.py",
                "run_cddfuse_base_p5b.py",
                "test_OS.py",
                "utils/Evaluator.py",
                "diagnose_lwpd_e2_gate_causality.py",
                "run_dcfd_frozen.py",
            ]
        },
    )
    return args, [p.image_pair(m, i) for i in ids], m, spec, ev


def components(arm, o, s, y, mask, loss):
    if o.size(0) != 1 or not torch.equal(s > 0, mask > 0.5):
        raise ValueError("Expected single aligned pair")
    _, li, g0 = loss.fusion_old(o, s, y, mask, 10.0)
    t = dict(
        valid=mask > 0.5,
        ao=loss.sobel(o),
        as_=loss.sobel(s),
        ti=torch.where(mask > 0.5, torch.maximum(o, s), o),
    )
    _, _, g3 = targets.fusion_loss("S3", y, t, loss.sobel)
    terms = {"S0": 10 * g0, "S3": 10 * g3}
    grads = {
        k: torch.autograd.grad(v, y, retain_graph=True)[0].detach()
        for k, v in terms.items()
    }
    gi = torch.autograd.grad(li, y, retain_graph=True)[0].detach()
    norms = {k: v.norm() for k, v in grads.items()}
    src, ref = DESIGN[arm]
    source, goal = norms[src], norms[ref]
    if not bool(torch.isfinite(source + goal)) or bool((source == 0) ^ (goal == 0)):
        raise ArithmeticError("Degenerate norm match")
    factor = (goal / source if source > 0 else y.new_tensor(1.0)).detach()
    structure = terms[src] * factor
    gs = torch.autograd.grad(structure, y, retain_graph=True)[0].detach()
    torch.testing.assert_close(gs.norm(), goal, rtol=2e-5, atol=1e-8)
    cosine = lambda l, r: torch.nn.functional.cosine_similarity(
        l.flatten(), r.flatten(), dim=0, eps=1e-12
    )
    stats = dict(
        intensity=li,
        grad_s0=g0,
        grad_s3=g3,
        scale=factor,
        s0_norm=norms["S0"],
        s3_norm=norms["S3"],
        structure_norm=gs.norm(),
        match_error=(gs.norm() - goal).abs(),
        norm_zero=(goal == 0).float(),
        direction_cos=cosine(grads["S0"], grads["S3"]),
        intensity_cos=cosine(gi, gs),
        fusion_norm=(gi + gs).norm(),
    )
    return li + structure, stats, grads


def forward(models, arm, o, s, mask, loss, probe=False):
    bo, do, bs, ds = train.encode_source_pair(models["encoder"], o, s)
    y = models["decoder"](
        o, models["base_fuse"](bo + bs), models["detail_fuse"](do + ds)
    )[0]
    fusion, stats, grads = components(arm, o, s, y, mask, loss)
    decomp = guard.stable_cc(do, ds).square() / (1.01 + guard.stable_cc(bo, bs))
    if probe:
        # Pull both unscaled structure gradients back through the same decoder Jacobian.
        args = tuple(w for model in models.values() for w in model.parameters())
        v0, v3 = [
            torch.autograd.grad(y, args, g, retain_graph=True) for g in grads.values()
        ]
        start = 0
        for name, model in models.items():
            stop = start + len(list(model.parameters()))
            left, right = [
                torch.cat([x.flatten() for x in v[start:stop]]) for v in (v0, v3)
            ]
            stats[name + "_cos"] = torch.nn.functional.cosine_similarity(
                left, right, dim=0, eps=1e-12
            )
            stats[name + "_s0"] = left.norm()
            stats[name + "_s3"] = right.norm()
            start = stop
    return fusion + 2 * decomp, dict(stats, decomp=decomp, fusion=fusion)


def setup(device, args, state, gen):
    models = train.build_models(device, "old_baseline")
    train.configure_trainability(models, "all")
    opts = train.make_optimizers(models, args)
    sched = train.make_schedulers(opts, args)
    train.load_model_weights(models, state)
    for k in opts:
        opts[k].load_state_dict(state["optimizers"][k])
        sched[k].load_state_dict(state["schedulers"][k])
    if state["epoch"] == 3:
        train.seed_everything(42)
        gen.manual_seed(42)
    else:
        d.restore(state["rng"], gen)
    return models, opts, sched


def epoch(models, opts, args, device, loader, folder, e):
    active = guard.check_modes(models, 2)
    train.set_train_mode(models, True, active)
    start = guard.snapshot_params(models, active)
    loss = d.FP32Losses().to(device)
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / f"e{e}_{uuid4().hex[:10]}"
    order = hashlib.sha256()
    stats = []
    probes = []
    windows = []
    scenes = []
    begin = perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    try:
        with log.with_suffix(".jsonl").open("x", encoding="utf8") as stream:
            for j, (o, s, mask, ids) in enumerate(loader):
                if j % 8 == 0:
                    scenes = []
                    for opt in opts.values():
                        opt.zero_grad(set_to_none=True)
                scenes.append(ids[0])
                for x in (o, s, mask):
                    order.update(x.numpy().tobytes())
                o, s, mask = [x.to(device) for x in (o, s, mask)]
                probe = j % 64 == 0
                total, values = forward(models, args.run_name, o, s, mask, loss, probe)
                guard.check_tensor_list(dict(values, loss=total), "loss")
                (total / 8).backward()
                guard.gradients(models, active)
                record = {k: float(v.detach()) for k, v in values.items()}
                if probe:
                    probes.append(dict(scene=ids[0], **record))
                stats.append(
                    dict(
                        scene=ids[0],
                        loss=float(total.detach()),
                        **{
                            k: v
                            for k, v in record.items()
                            if not k.startswith(tuple(name + "_" for name in active))
                        },
                    )
                )
                if (j + 1) % 8 == 0:
                    norms = guard.clip_checked(models, active, args.clip_grad)
                    before = guard.snapshot_params(models, active)
                    for opt in opts.values():
                        opt.step()
                    delta = guard.updates(models, before)
                    windows.append(
                        dict(
                            step=len(windows) + 1,
                            scenes=scenes,
                            grad_l2=norms,
                            update_l2=delta,
                        )
                    )
                    guard.write_window(stream, windows[-1])
                if j == 0 or (j + 1) % 32 == 0:
                    print(
                        args.run_name,
                        e,
                        j + 1,
                        "loss",
                        stats[-1]["loss"],
                        "steps",
                        len(windows),
                        flush=True,
                    )
        if len(windows) != 128 or len(stats) != 1024:
            raise ValueError("Incomplete epoch")
        change = guard.updates(models, start)
        summary = {
            k: float(np.mean([v[k] for v in stats])) for k in stats[0] if k != "scene"
        }
        for k in active:
            for key in ("grad_l2", "update_l2"):
                vals = [v[key][k] for v in windows]
                summary[k + "_" + key + "_min"] = min(vals)
                summary[k + "_" + key + "_mean"] = float(np.mean(vals))
            summary[k + "_net_update_l2"] = change[k]
            summary[k + "_clipped"] = sum(
                v["grad_l2"][k] > args.clip_grad for v in windows
            )
        summary.update(
            optimizer_steps=len(windows),
            skipped=0,
            seconds=perf_counter() - begin,
            peak_mib=torch.cuda.max_memory_allocated(device) / 2**20,
            max_match_error=max(v["match_error"] for v in stats),
        )
        summary = guard.finish_stats(summary, windows, log)
        a.table(log.with_suffix(".csv"), stats)
        a.table(log.with_suffix(".probe.csv"), probes)
        return dict(epoch=e, augmented_sha=order.hexdigest(), **summary)
    except Exception as err:
        p.write(
            log.with_suffix(".failure.json"),
            dict(
                epoch=e,
                arm=args.run_name,
                scenes=scenes,
                steps=len(windows),
                error=repr(err),
            ),
        )
        raise


def load(root, arm, e, token):
    state = d.load_state(d.ckpt(root, arm, e))
    if (state["token"], state["arm"], state["epoch"] + 1, state["args"]["amp"]) != (
        token,
        arm,
        e,
        False,
    ):
        raise ValueError("Checkpoint mismatch")
    if [v["epoch"] for v in state["history"]] != list(range(5, e + 1)):
        raise ValueError("Epoch gap")
    for k in KEYS:
        steps = (4000 if k in ("encoder", "decoder") else 0) + (e - 4) * 128
        opt = state["optimizers"][k]["state"]
        if not opt or any(int(z["step"]) != steps for z in opt.values()):
            raise ValueError("Adam steps " + k)
        for field in ("exp_avg", "exp_avg_sq"):
            guard.check_tensor_list(
                {str(i): z[field] for i, z in opt.items()}, k + field
            )
        if not any(z["exp_avg_sq"].any() for z in opt.values()):
            raise ValueError("Empty Adam " + k)
    return state


def entry(group, arm, *args):
    row = guard.pilot.entry(group, arm, *args)
    row.update(
        method="P6-D1-B " + arm,
        parent_checkpoint=d.E4.as_posix(),
        parent_checkpoint_sha256=d.E4_SHA,
    )
    return row


def fit(root, recipe, pairs, m, spec, device, end):
    token = a.digest(spec)
    save_once(root / "protocol.json", spec)
    manifest = root / "train_split.json"
    save_once(manifest, selected(m, "train", spec["train_ids"]))
    for e in range(5, end + 1):
        orders = set()
        for arm in ARMS:
            path = d.ckpt(root, arm, e)
            if not path.exists():
                args = copy(recipe)
                args.output_dir = root
                args.run_name = arm
                train.seed_everything(42)
                loader, gen = d.make_loader(pairs, args)
                parent = d.phase1_state() if e == 5 else load(root, arm, e - 1, token)
                models, opts, sched = setup(device, args, parent, gen)
                history = [] if e == 5 else parent["history"]
                history.append(
                    epoch(models, opts, args, device, loader, path.parent, e)
                )
                for k in opts:
                    sched[k].step()
                    for g in opts[k].param_groups:
                        g["lr"] = max(g["lr"], args.min_lr)
                d.snapshot(
                    path,
                    dict(
                        token=token,
                        arm=arm,
                        epoch=e - 1,
                        args=vars(args),
                        rng=d.capture(gen),
                        history=history,
                        **{v: models[k].state_dict() for k, v in KEYS.items()},
                        optimizers={k: v.state_dict() for k, v in opts.items()},
                        schedulers={k: v.state_dict() for k, v in sched.items()},
                    ),
                )
                del models, opts, sched
            state = load(root, arm, e, token)
            row = state["history"][-1]
            orders.add((row["sample_order"], row["augmented_sha"]))
            if len(orders) != 1:
                raise ValueError("Data order or augmentation mismatch")
            raw = path.parent / f"history_e{e}.json"
            save_once(raw, state["history"])
            d.register_many(
                [
                    entry(
                        f"QXS-P6D1B-{token[:12]}-TRAIN-E{e}",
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
            print("Ready", path, flush=True)


def summarize(work, ids, records, ev, smoke=False):
    names = tuple(records["B0", ids[0]]["extra"])
    samples = {}
    trials = []
    for arm in ARMS:
        samples[arm] = []
        for i in ids:
            r = records[arm, i]
            if r["layout"] != records["B0", i]["layout"]:
                raise ValueError("ROI mismatch")
            samples[arm].append((r["scores"], [r["extra"][n] for n in names], ()))
            trials.extend(dict(scene=i, **v) for v in r["trials"])
    a.table(work / "trials.csv", trials)
    means = d.summarize(
        work, ids, samples, PAIRS, diagnostic_fields=(), source_metrics=names
    )
    p.write(work / "registry_metrics.json", means)
    rows = []
    joint = []
    keys = (
        "sar_private_S_projection",
        "sar_private_S_alignment",
        "sar_private_S_overshoot",
        "SSIM_O",
    )
    for u, v in PAIRS:
        for i in ids:
            if any(records[k, i]["extra"][h] is None for h in keys for k in ARMS):
                continue
            proj, align, over, ssim = [
                records[v, i]["extra"][h] - records[u, i]["extra"][h] for h in keys
            ]
            joint.append(
                dict(
                    scene=i,
                    control=u,
                    candidate=v,
                    projection=proj,
                    alignment=align,
                    overshoot=over,
                    ssim_o=ssim,
                    reduced_and_retained=int(over < 0 and proj >= -0.01),
                )
            )
    p.rows(
        work / "joint.csv",
        [
            "scene",
            "control",
            "candidate",
            "projection",
            "alignment",
            "overshoot",
            "ssim_o",
            "reduced_and_retained",
        ],
        [list(x.values()) for x in joint],
    )
    for j, name in enumerate((*d.METRICS, *names)):
        data = np.asarray(
            [[(*v[0], *v[1])[j] for v in samples[k]] for k in ARMS], float
        )
        for layer in ["all"] if smoke else ["all", "LL", "LH", "HL", "HH"]:
            keep = np.isfinite(data).all(0) & np.array(
                [layer == "all" or ev["strata"][i] == layer for i in ids]
            )
            x = data[:, keep]
            n = x.shape[1]
            if not n:
                continue
            contrasts = {
                v + "-" + u: x[ARMS.index(v)] - x[ARMS.index(u)] for u, v in PAIRS
            }
            contrasts["interaction"] = (x[1] - x[2]) - (x[3] - x[0])
            for label, delta in contrasts.items():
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
                rows.append(
                    dict(
                        stratum=layer,
                        metric=name,
                        contrast=label,
                        n=n,
                        delta=delta.mean(),
                        ci_low=lo,
                        ci_high=hi,
                        increases=int((delta > 0).sum()),
                    )
                )
    a.table(work / "contrasts.csv", rows)


def evaluate(root, ev, m, e, cohort, device, smoke=False):
    ids = ["4666"] if smoke else ev["cohorts"][cohort]
    paths = {k: d.E4 if smoke else d.ckpt(root, k, e) for k in ARMS}
    hashes = {k: p.sha(path) for k, path in paths.items()}
    inputs = {i: [p.sha(path) for path in p.image_pair(m, i)] for i in ids}
    plan = dict(
        ev=ev,
        cohort=cohort,
        epoch=e,
        smoke=smoke,
        ids=ids,
        checkpoint_hashes=hashes,
        inputs=inputs,
    )
    token = a.digest(plan)
    out = OUT / ("smoke_" + uuid4().hex if smoke else f"{token[:12]}_e{e}_{cohort}")
    print(out, flush=True)
    if not out.exists():
        work = out.with_name("." + out.name + "-pending")
        save_once(work / "plan.json", plan)
        records = {}
        orders = set()
        for arm in ARMS:
            state = d.phase1_state() if smoke else load(root, arm, e, ev["training"])
            if not smoke:
                orders.add(
                    tuple(
                        (x["augmented_sha"], x["sample_order"])
                        for x in state["history"]
                    )
                )
                if len(orders) != 1:
                    raise ValueError("Unmatched training order")
            models = train.build_models(device, "old_baseline")
            train.load_model_weights(models, state)
            for model in models.values():
                model.eval().requires_grad_(False)
            folder = work / arm
            (folder / "rgb").mkdir(parents=True, exist_ok=True)
            for j, i in enumerate(ids, 1):
                path = folder / "rgb" / (i + ".png")
                cache = folder / (i + ".json")
                if not cache.exists():
                    pair = p.image_pair(m, i)
                    if [p.sha(x) for x in pair] != inputs[i]:
                        raise ValueError("Changed source")
                    if path.exists():
                        path.rename(path.with_suffix("." + uuid4().hex + ".bak"))
                    row = base.measure(models, arm, pair, path, device)
                    save_once(cache, dict(token=token, arm=arm, scene=i, **row))
                row = p.read(cache)
                if (row["token"], row["arm"], row["scene"], row["rgb"]) != (
                    token,
                    arm,
                    i,
                    p.sha(path),
                ):
                    raise ValueError("Invalid scene cache")
                records[arm, i] = row
                print(arm, cohort, j, i, flush=True)
            del models
        summarize(work, ids, records, ev, smoke)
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
                epoch=e,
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
        raise ValueError("Evaluation changed")
    scores = out / "registry_metrics.json"
    entries = []
    for arm, v in p.read(scores).items():
        item = entry(
            f"QXS-P6D1B-{token[:12]}-E{e}-{cohort.upper()}",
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
            metrics=v,
            metric_profile="paper",
            output_policy=ev["policy"],
            metric_source=dict(
                type="json_paths",
                path=scores.as_posix(),
                paths={h: [arm, h] for h in v},
            ),
        )
        entries.append(item)
    d.register_many(entries)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["check", "smoke", "train", "evaluate", "all"])
    cli.add_argument("--until", type=int, choices=(5, 6, 7), default=5)
    cli.add_argument("--cohort", choices=("dev", "confirm"), default="dev")
    cli.add_argument("--device", choices=["cuda"], required=True)
    cli.add_argument("--metric-profile", choices=["paper"], required=True)
    flags = cli.parse_args()
    guard.configure()
    device = d.cuda_device(flags.device)
    args, pairs, m, spec, ev = protocol(device)
    root = ROOT / ev["training"][:12]
    print(
        root,
        ev["training"],
        "E4 ->",
        flags.until,
        "FP32",
        d.device_identity(device)["name"],
        flush=True,
    )
    if flags.mode == "check":
        models, opts, sched = setup(device, args, d.phase1_state(), torch.Generator())
        print(
            "E4 restored", [(k, len(opts[k].state), sched[k].last_epoch) for k in opts]
        )
        return
    if flags.mode == "smoke":
        return evaluate(root, ev, m, 4, "smoke", device, True)
    if flags.mode in ("train", "all"):
        save_once(OUT / a.digest(ev)[:12] / "split_plan.json", ev)
        fit(root, args, pairs, m, spec, device, flags.until)
    if flags.mode in ("evaluate", "all"):
        if p.read(root / "protocol.json") != spec:
            raise ValueError("Wrong training protocol")
        evaluate(root, ev, m, flags.until, flags.cohort, device)
    print("OK", root)


if __name__ == "__main__":
    main()
