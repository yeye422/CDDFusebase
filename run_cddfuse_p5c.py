"""P5-C E7 matched ablation. Use run_cddfuse_p5c.cmd check or all."""

import argparse
from copy import copy
from itertools import combinations
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4
import hashlib
import json
import cv2
import numpy as np
import torch
import cddfuse_p5c as arch
import run_cddfuse_base_p5b as b
from run_cddfuse_base_p5b import a, p, d, exp, audit

train = d.train
ARMS = arch.ARMS
ROOT = Path("models/cddfuse_p5c_v1")
OUT = Path("test_result/cddfuse_p5c_v1")
CST = Path(
    "test_result/cst_p0_v1_val64_reviewed_22326/p0a_source_transfer/run_metadata.json"
)
BASE = d.ckpt(exp.ROOT, "R5", 7)
KEYS = {
    "encoder": "CDDF_Encoder",
    "decoder": "CDDF_Decoder",
    "base_fuse": "BaseFuseLayer",
    "detail_fuse": "DetailFuseLayer",
}


def build(arm, device):
    models = train.build_models(device, "old_baseline")
    if arm != "C0":
        with torch.random.fork_rng(devices=[]):
            models["encoder"] = arch.Encoder(models["encoder"], arm).to(device)
    return models


def count(models):
    return sum(t.numel() for model in models.values() for t in model.parameters())


def load_c0():
    return exp.check_checkpoint("R5", 7, a.HASHES["R5"])


def protocol(device):
    args = d.control.control_args()
    splits, m = d.manifest_pairs(p.DATA, p.MANIFEST)
    d.validate_manifest_splits(m)
    _, old = a.protocol(False)
    recipe = p.read(exp.ROOT / "protocol.json")
    if (
        len(splits["train"]) != 8000
        or a.digest(recipe) != exp.LOCK
        or p.sha(BASE) != a.HASHES["R5"]
    ):
        raise ValueError("Unexpected R5 archive")
    config = json.loads(json.dumps(vars(args), default=str))
    matched = recipe["training"].copy()
    matched.pop("p4d_init_sha256")
    matched["init_checkpoint"] = "none"
    if config != matched or args.resume or d.SEED != 42 or args.phase1_epochs != 4:
        raise ValueError("R5 schedule drift")
    for f, h in recipe["source"].items():
        path = Path(f) if Path(f).exists() else Path("utils") / f
        if p.sha(path) != h:
            raise ValueError("R5 dependency changed " + f)
    if p.sha(exp.exp.__file__) != recipe["code"]:
        raise ValueError("R5 loss changed")
    spec = dict(
        version=1,
        training=config,
        phase2="R5",
        phase2_seed=42,
        parent=exp.LOCK,
        source_manifest=p.SPLIT_SHA,
        arms=list(ARMS),
        device=d.device_identity(device),
        code={
            Path(f).name: p.sha(f)
            for f in [arch.__file__, __file__, exp.exp.__file__, exp.__file__]
        },
        numpy=np.__version__,
        opencv=cv2.__version__,
        torch=str(torch.__version__),
    )
    if a.digest(p.read(b.OLD / "plan.json")) != b.PARENT:
        raise ValueError("P5-A split drift")
    cst = set(map(str, p.read(CST)["scene_ids"]))
    if len(cst) != 64:
        raise ValueError("CST list drift")
    excluded = set(old["excluded"]) | set(p.read(b.OLD / "plan.json")["ids"]) | cst
    pool = sorted(set(map(str, m["splits"]["val"])) - excluded, key=int)
    ids = np.random.default_rng(20261218).choice(pool, 128, replace=False).tolist()
    evaluation = dict(
        training=a.digest(spec),
        c0=a.HASHES["R5"],
        seed=20261218,
        pool=len(pool),
        excluded=sorted(excluded, key=int),
        cohorts=dict(dev=ids[:64], confirm=ids[64:]),
        paper="saved_rgb_uint8_then_y",
        code={**old["code"], "audit": p.sha(audit.__file__), "p5b": p.sha(b.__file__)},
    )
    return args, splits["train"], m, spec, evaluation


def save_once(path, obj):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + uuid4().hex + ".tmp")
        p.write(tmp, obj)
        tmp.rename(path)
    if p.read(path) != obj:
        raise ValueError("Metadata mismatch " + str(path))


def check(root, arm, e, token):
    path = d.ckpt(root, arm, e)
    state = d.load_state(path)
    if (
        state["epoch"] + 1,
        state["args"]["p5c_arm"],
        state["args"]["p5c_protocol"],
    ) != (e, arm, token) or [x["epoch"] for x in state["history"]] != list(
        range(1, e + 1)
    ):
        raise ValueError("Unrelated resume state")
    return state


def training_entry(root, arm, e, token, state):
    path = d.ckpt(root, arm, e)
    history = path.parent / f"history_e{e}.json"
    save_once(history, state["history"])
    group = f"QXS-P5C-{token[:12]}-TRAIN-E{e}"
    return dict(
        id=group + "-" + arm,
        comparable_group=group,
        task="training",
        status="training_complete",
        dataset="QXS-SAROPT",
        split="train",
        offset=0,
        sample_count=8000,
        method="P5C " + arm,
        checkpoint=path.as_posix(),
        checkpoint_sha256=p.sha(path),
        split_manifest=p.MANIFEST.as_posix(),
        split_manifest_sha256=p.SPLIT_SHA,
        result_dir=path.parent.as_posix(),
        metadata_path=(root / "protocol.json").as_posix(),
        raw_metrics=history.as_posix(),
        metrics={},
    )


def resume(state, models, opts, sched, scaler, gen):
    train.load_model_weights(models, state)
    for name in opts:
        opts[name].load_state_dict(state["optimizers"][name])
        sched[name].load_state_dict(state["schedulers"][name])
    scaler.load_state_dict(state["scaler"])
    d.restore(state["rng"], gen)


@torch.inference_mode()
def reconstruction_monitor(models, device):
    """Fixed engineering probe only. Never used to rank or choose checkpoints."""
    pair = p.image_pair(p.read(p.MANIFEST), "4666")
    _, _, _, sources = d.source_pair(pair, device)
    result = {}
    enc = models["encoder"]
    dec = models["decoder"]
    modes = enc.training, dec.training
    enc.eval()
    dec.eval()
    try:
        for source, image in zip(("opt", "sar"), sources):
            base, detail, x = enc(image)
            y = dec(image, base, detail)[0]
            mask = (
                image > 0
                if source == "sar"
                else torch.ones_like(image, dtype=torch.bool)
            )
            values = branch_stats(enc, x)
            values.update(
                mae=float((y - image).abs()[mask].mean()),
                base_rms=float(base.square().mean().sqrt()),
                detail_rms=float(detail.square().mean().sqrt()),
            )
            result.update({f"probe4666_{source}_{k}": v for k, v in values.items()})
    finally:
        enc.train(modes[0])
        dec.train(modes[1])
    return result


def fit(root, arm, end, recipe, pairs, device, token):
    if arm not in ARMS[1:]:
        raise ValueError("C0 is archive only")
    args = copy(recipe)
    args.run_name = arm
    args.output_dir = root
    args.p5c_arm = arm
    args.p5c_protocol = token
    existing = [e for e in range(1, end + 1) if d.ckpt(root, arm, e).exists()]
    if existing != list(range(1, len(existing) + 1)):
        raise ValueError("Missing intermediate checkpoint")
    last = len(existing)
    if last:
        entries = []
        for e in existing:
            state = check(root, arm, e, token)
            entries.append(training_entry(root, arm, e, token, state))
        d.register_many(entries)
        if last == end:
            return
    train.seed_everything(args.seed)
    loader, gen = d.make_loader(pairs, args)
    models = build(arm, device)
    train.configure_trainability(models, args.training_policy)
    opts = train.make_optimizers(models, args)
    sched = train.make_schedulers(opts, args)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)
    history = []
    if last:
        resume(state, models, opts, sched, scaler, gen)
        history = state["history"]
    for e in range(last + 1, end + 1):
        phase = 1 if e <= 4 else 2
        if e == 5:
            train.seed_everything(d.SEED)
            gen.manual_seed(d.SEED)
        loss = (d.FP32Losses() if phase == 1 else exp.exp.AblationLoss("R5")).to(device)
        print(arm, "E", e, "phase", phase, "params", count(models), flush=True)
        with patch.object(train, "cc", d.fp32_cc):
            stats = d.full.full_image_epoch(
                models, loss, loader, device, phase, args, opts, scaler
            )
        stats["skipped_windows"] = (
            len(loader) // args.accumulation_steps - stats["optimizer_steps"]
        )
        if phase == 2:
            if loss.count != len(loader):
                raise ValueError("Incomplete R5 supervision")
            stats.update({k: float(v / loss.count) for k, v in loss.stats.items()})
        if e == 4:
            probe = reconstruction_monitor(models, device)
            stats.update(probe)
            print(arm, "E4 monitor", probe, flush=True)
        if not stats["optimizer_steps"] or not np.isfinite(list(stats.values())).all():
            raise ArithmeticError("Invalid epoch")
        for name in train.active_names(models, phase):
            sched[name].step()
            for group in opts[name].param_groups:
                group["lr"] = max(group["lr"], args.min_lr)
        history.append(
            dict(epoch=e, phase=phase, **{k: float(v) for k, v in stats.items()})
        )
        state = dict(
            epoch=e - 1,
            args=vars(args),
            history=history,
            rng=d.capture(gen),
            **{key: models[name].state_dict() for name, key in KEYS.items()},
            optimizers={k: v.state_dict() for k, v in opts.items()},
            schedulers={k: v.state_dict() for k, v in sched.items()},
            scaler=scaler.state_dict(),
        )
        d.snapshot(d.ckpt(root, arm, e), state)
        d.register_many([training_entry(root, arm, e, token, state)])
        print(arm, "saved", e, flush=True)


def branch_stats(enc, x):
    if not isinstance(enc, arch.Encoder):
        return {}
    u, v, t = enc.split(x)
    power = lambda y: y.float().square().sum(1)
    res = dict(
        detail_fraction=float(
            power(v).mean() / (power(u).mean() + power(v).mean()).clamp_min(1e-12)
        )
    )
    if t is not None:
        res.update(
            theta_abs=float(t.abs().mean()),
            theta_spatial_std=float(t.std((-2, -1)).mean()),
            max_energy_error=float(
                (
                    (power(u) + power(v) - power(x)).abs() / power(x).clamp_min(1e-8)
                ).max()
            ),
        )
    return res


@torch.inference_mode()
def measure(models, arm, pair, rgb, device):
    _, s, col, (o, x) = d.source_pair(pair, device)
    enc = models["encoder"]
    bo, do, xo = enc(o)
    bs, ds, xs = enc(x)

    def fuse(bb, dd):
        return models["decoder"](
            o, models["base_fuse"](bo + bb), models["detail_fuse"](do + dd)
        )[0]

    y = fuse(bs, ds)
    torch.testing.assert_close(
        y, a.forward_variant(models, "original", o, x)[0], rtol=0, atol=1e-6
    )
    bgr, expected = a.compose_rgb_y(d.quantize(y), col)
    p.atomic_rgb(rgb, cv2.imencode(".png", bgr)[1].tobytes())
    vec, _, _ = p.score_one(rgb, pair, hashlib.sha256(expected.tobytes()).hexdigest())
    saved = cv2.cvtColor(cv2.imread(str(rgb)), cv2.COLOR_BGR2YCrCb)[:, :, 0]
    raw = dict(zip(d.METRICS, vec))
    diag = audit.diagnose(
        col[:, :, 0], s, saved, audit.source_masks(col[:, :, 0], s), raw, device
    )
    extra = {k: v for k, v in diag.items() if k not in raw}
    info, private = a.layout(col[:, :, 0], s)
    trials = []
    ref = a.array(y)
    for tag, sp, dx, mask in b.perturb(x, a.probes(s, info, private)):
        diff = a.array(fuse(*enc(sp)[:2])) - ref
        e = (dx**2).sum()
        trials.append(
            dict(
                arm=arm,
                **tag,
                proj=float((diff * dx).sum() / e),
                gain=float(np.sqrt((diff**2).sum() / e)),
                outside=float(np.sqrt((diff[~mask] ** 2).sum() / e)),
            )
        )
    for scale in (1.0, 0.5):
        for kind in b.PROBES:
            rows = [r for r in trials if r["kind"] == kind and r["scale"] == scale]
            for metric in ("proj", "gain", "outside"):
                extra[f"{kind}_{metric}_{scale}"] = (
                    np.mean([r[metric] for r in rows]) if rows else np.nan
                )
    return dict(
        rgb=p.sha(rgb),
        scores=b.clean(vec),
        extra=dict(zip(extra, b.clean(extra.values()))),
        branch=dict(opt=branch_stats(enc, xo), sar=branch_stats(enc, xs)),
        layout=info,
        trials=trials,
    )


def summarize(work, ids, rows):
    samples = {}
    trials = []
    branch = []
    names = tuple(rows["C0", ids[0]]["extra"])
    for arm in ARMS:
        samples[arm] = []
        for i in ids:
            r = rows[arm, i]
            if r["layout"] != rows["C0", i]["layout"]:
                raise ValueError("ROI drift")
            samples[arm].append((r["scores"], [r["extra"][t] for t in names], ()))
            trials.extend(dict(scene=i, **v) for v in r["trials"])
            for key, stats in r["branch"].items():
                if stats:
                    branch.append(
                        dict(
                            scene=i,
                            arm=arm,
                            source=key,
                            **{
                                name: stats.get(name)
                                for name in (
                                    "detail_fraction",
                                    "theta_abs",
                                    "theta_spatial_std",
                                    "max_energy_error",
                                )
                            },
                        )
                    )
    a.table(work / "trials.csv", trials)
    a.table(work / "branch.csv", branch)
    pairs = list(combinations(ARMS, 2))
    scores = d.summarize(
        work, ids, samples, pairs, diagnostic_fields=(), source_metrics=names
    )
    p.write(work / "registry_metrics.json", scores)
    keys = (
        "sar_private_S_overshoot",
        "sar_private_S_projection",
        "sar_private_S_alignment",
        "SSIM_O",
    )
    joint = []
    for i in ids:
        if any(rows[arm, i]["extra"][n] is None for arm in ARMS for n in keys):
            continue
        for u, v in pairs:
            over, proj, align, opt = [
                rows[v, i]["extra"][n] - rows[u, i]["extra"][n] for n in keys
            ]
            joint.append(
                dict(
                    scene=i,
                    control=u,
                    candidate=v,
                    over_delta=over,
                    projection_delta=proj,
                    alignment_delta=align,
                    ssim_o_delta=opt,
                    reduced_and_retained=int(over < 0 and proj >= -0.01),
                )
            )
    p.rows(
        work / "joint.csv",
        [
            "scene",
            "control",
            "candidate",
            "over_delta",
            "projection_delta",
            "alignment_delta",
            "ssim_o_delta",
            "reduced_and_retained",
        ],
        [list(r.values()) for r in joint],
    )


def evaluate(root, plan, m, cohort, device, smoke=False):
    ids = ["4666"] if smoke else plan["cohorts"][cohort]
    paths = {arm: BASE if arm == "C0" else d.ckpt(root, arm, 7) for arm in ARMS}
    hashes = {
        arm: p.sha(path) for arm, path in paths.items() if not smoke or arm == "C0"
    }
    if hashes["C0"] != a.HASHES["R5"]:
        raise ValueError("Wrong R5")
    inputs = {i: [p.sha(f) for f in p.image_pair(m, i)] for i in ids}
    spec = dict(
        plan=plan,
        cohort=cohort,
        ids=ids,
        inputs=inputs,
        checkpoint_hashes=hashes,
        smoke=smoke,
    )
    token = a.digest(spec)
    out = OUT / ("smoke_" + uuid4().hex if smoke else token[:12] + "_" + cohort)
    print("Evaluation", out, flush=True)
    if not out.exists():
        work = out.with_name("." + out.name + "-pending")
        save_once(work / "plan.json", spec)
        rows = {}
        params = {}
        for arm in ARMS:
            train.seed_everything(d.SEED)
            models = build(arm, device)
            if arm == "C0":
                train.load_model_weights(models, load_c0())
            elif not smoke:
                train.load_model_weights(models, check(root, arm, 7, plan["training"]))
            for model in models.values():
                model.eval().requires_grad_(False)
            params[arm] = count(models)
            folder = work / arm
            (folder / "rgb").mkdir(parents=True, exist_ok=True)
            for j, i in enumerate(ids):
                path = folder / "rgb" / (i + ".png")
                cache = folder / (i + ".json")
                if not cache.exists():
                    pair = p.image_pair(m, i)
                    if [p.sha(f) for f in pair] != inputs[i]:
                        raise ValueError("Source drift")
                    if path.exists():
                        path.rename(path.with_suffix("." + uuid4().hex + ".bak"))
                    result = measure(models, arm, pair, path, device)
                    save_once(cache, dict(token=token, arm=arm, scene=i, **result))
                r = p.read(cache)
                if (r["token"], r["arm"], r["scene"], r["rgb"]) != (
                    token,
                    arm,
                    i,
                    p.sha(path),
                ):
                    raise ValueError("Invalid cache")
                rows[arm, i] = r
                print(arm, cohort, j + 1, i, flush=True)
            del models
        if smoke and rows["C2", "4666"]["rgb"] != rows["C3", "4666"]["rgb"]:
            raise ValueError("Initial C2/C3 mismatch")
        summarize(work, ids, rows)
        manifest = work / "selected_split_manifest.json"
        p.write(
            manifest,
            dict(
                dataset="QXS-SAROPT",
                optical_dir=m["optical_dir"],
                sar_dir=m["sar_dir"],
                source_manifest_sha256=p.SPLIT_SHA,
                splits=dict(train=[], val=ids, test=[]),
            ),
        )
        artifacts = {
            f.relative_to(work).as_posix(): p.sha(f)
            for f in work.rglob("*")
            if f.is_file() and f.name != "run_metadata.json"
        }
        p.write(
            work / "run_metadata.json",
            dict(
                protocol=token,
                checkpoint_hashes=hashes,
                parameters=params,
                device=d.device_identity(device),
                epoch=None if smoke else 7,
                metric_profile="paper",
                output_policy=plan["paper"],
                manifest_sha256=p.sha(manifest),
                artifacts=artifacts,
            ),
        )
        work.rename(out)
    if smoke:
        return
    manifest = out / "selected_split_manifest.json"
    scores = out / "registry_metrics.json"
    meta = p.read(out / "run_metadata.json")
    if (
        meta["protocol"] != token
        or p.read(manifest)["splits"]["val"] != ids
        or any(p.sha(out / f) != h for f, h in meta["artifacts"].items())
    ):
        raise ValueError("Evaluation changed")
    group = f"QXS-P5C-E7-{token[:12]}-{cohort.upper()}"
    d.register_many(
        [
            dict(
                id=group + "-" + arm,
                comparable_group=group,
                task="diagnostic",
                status="validation_complete",
                method="P5C R5 " + arm,
                dataset="QXS-SAROPT",
                split="val",
                offset=0,
                sample_count=len(ids),
                split_manifest=manifest.as_posix(),
                split_manifest_sha256=p.sha(manifest),
                checkpoint=paths[arm].as_posix(),
                checkpoint_sha256=hashes[arm],
                result_dir=(out / arm).as_posix(),
                raw_metrics=(out / arm / "metrics.csv").as_posix(),
                metadata_path=(out / "run_metadata.json").as_posix(),
                metrics=values,
                metric_profile="paper",
                output_policy=plan["paper"],
                metric_source=dict(
                    type="json_paths",
                    path=scores.as_posix(),
                    paths={h: [arm, h] for h in values},
                ),
            )
            for arm, values in p.read(scores).items()
        ]
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["check", "smoke", "train", "evaluate", "all"])
    parser.add_argument("--arms", choices=ARMS[1:], nargs="+")
    parser.add_argument("--until", default=7, type=int, choices=range(1, 8))
    parser.add_argument("--cohort", choices=["dev", "confirm", "both"], default="both")
    parser.add_argument("--device", choices=["cuda"], required=True)
    parser.add_argument("--metric-profile", choices=["paper"], required=True)
    cli = parser.parse_args()
    if cli.mode != "train" and (cli.arms or cli.until != 7):
        parser.error("--arms/--until apply only to train")
    device = d.cuda_device(cli.device)
    args, pairs, m, spec, plan = protocol(device)
    token = plan["training"]
    root = ROOT / token[:12]
    print(
        device,
        spec["device"]["name"],
        root,
        "pool",
        plan["pool"],
        "dev64 confirm64",
        flush=True,
    )
    if cli.mode == "check":
        for arm in ARMS:
            train.seed_everything(d.SEED)
            models = build(arm, device)
            if arm == "C0":
                train.load_model_weights(models, load_c0())
            print(arm, count(models), "params")
        return
    if cli.mode == "smoke":
        evaluate(root, plan, m, "smoke", device, True)
        return
    if cli.mode in ("train", "all"):
        save_once(root / "protocol.json", spec)
        save_once(OUT / a.digest(plan)[:12] / "split_plan.json", plan)
        for arm in cli.arms or ARMS[1:]:
            fit(root, arm, cli.until, args, pairs, device, token)
    if cli.mode in ("evaluate", "all"):
        if p.read(root / "protocol.json") != spec:
            raise ValueError("Training protocol mismatch")
        for cohort in ("dev", "confirm") if cli.cohort == "both" else (cli.cohort,):
            evaluate(root, plan, m, cohort, device)
    print("OK", root)


if __name__ == "__main__":
    main()
