"""P6-A2: isolated full-precision rerun of the matched P6-A pilot."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

import cv2
import numpy as np
import torch
import run_cddfuse_p6a as pilot
from run_cddfuse_p6a import a, d, p, exp, train, KEYS, save_once

ROOT = Path("models/cddfuse_p6a2_v1")
OUT = Path("test_result/cddfuse_p6a2_v1")
OLD = pilot.ROOT / "78aaeccc545f" / "protocol.json"
OLD_SHA = "6f6ae657cb4335609e50f9591c134636c248d7dca1a082e9fe23e482b9dc1cbe"
MIN_STD = 1e-6
ORIGINAL_STATS = pilot.code_stats
ORIGINAL_ENTRY = pilot.entry


def configure():
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    cv2.setNumThreads(1)


def stable_cc(left, right, counters=None):
    """Keep legacy channel averaging. Constant channels have zero value and gradient."""
    with torch.autocast(left.device.type, enabled=False):
        x, y = left.float().flatten(2), right.float().flatten(2)
        x = x - x.mean(-1, keepdim=True)
        y = y - y.mean(-1, keepdim=True)
        nx, ny = torch.linalg.vector_norm(x, dim=-1), torch.linalg.vector_norm(
            y, dim=-1
        )
        floor = MIN_STD * x.shape[-1] ** 0.5
        active = (nx > floor) & (ny > floor)
        if counters is not None:
            counters.append(
                torch.stack(
                    ((~active).float().mean(), ((nx == 0) | (ny == 0)).float().mean())
                )
            )
        denominator = torch.finfo(torch.float32).eps + nx.clamp_min(
            floor
        ) * ny.clamp_min(floor)
        corr = (x * y).sum(-1) / denominator
        return torch.where(active, corr, 0.0).clamp(-1.0, 1.0).mean()


def protocol(device):
    args, pairs, m, spec = pilot.protocol(device)
    if p.sha(OLD) != OLD_SHA:
        raise ValueError("P6-A reference plan changed")
    old = p.read(OLD)
    for key in (
        "train_ids",
        "pilot",
        "dev",
        "confirm",
        "parent",
        "schedule",
        "training",
        "loss",
        "code",
    ):
        if old[key] != spec[key]:
            raise ValueError("P6-A mismatch: " + key)
    if len(pairs) != 1024 or len(spec["pilot"]) != 16 or args.accumulation_steps != 8:
        raise ValueError("Expected train1024/dev16")
    args.amp = False
    spec["training"]["amp"] = False
    spec.update(
        revision="P6-A2",
        parent_plan_sha256=OLD_SHA,
        precision="FP32/no TF32/no scaler",
        cc_min_std=MIN_STD,
        runner=p.sha(Path(__file__)),
    )
    return args, pairs, m, spec


def code_stats(codes, mask):
    result = ORIGINAL_STATS(codes, mask)
    n = mask.sum().clamp_min(1)
    for src, code in zip(("o", "s"), codes):
        for name, x in zip(("common", "private"), code.chunk(2, 1)):
            x = x.float()
            k = f"{src}_{name}_"
            centered = ((x - (x * mask).sum((2, 3), keepdim=True) / n) * mask).flatten(
                2
            )[0]
            cov = (centered @ centered.T) / n
            power = cov.trace()
            result[k + "centered_rank"] = float(
                power.square() / cov.square().sum().clamp_min(1e-30)
            )
            result[k + "dead_fraction"] = float(
                ((x * mask).abs().amax((2, 3)) == 0).float().mean()
            )
            result[k + "low_std_fraction"] = float(
                (cov.diagonal() <= MIN_STD**2).float().mean()
            )
            result[k + "variance"] = float(cov.diagonal().mean())
    return result


def entry(group, *args):
    item = ORIGINAL_ENTRY(group.replace("QXS-P6A-", "QXS-P6A2-"), *args)
    item["method"] = item["method"].replace("P6A ", "P6A2 ")
    return item


def check_tensor_list(tensors, context):
    # Reduce on device, synchronizing once on the normal path.
    flags = torch.stack([torch.isfinite(v).all() for v in tensors.values()])
    if not bool(flags.all()):
        bad = [k for k, ok in zip(tensors, flags.tolist()) if not ok]
        raise FloatingPointError(f"{context}: non-finite {bad}")


def gradients(models, active):
    result = {}
    for key in active:
        for name, w in models[key].named_parameters():
            if not w.requires_grad:
                continue
            if w.grad is None:
                raise RuntimeError(f"Disconnected {key}.{name}")
            result[f"{key}.{name}"] = w.grad
    check_tensor_list(result, "gradient")
    return result


def clip_checked(models, active, clip):
    norms = {}
    for key in active:
        norm = float(
            torch.nn.utils.clip_grad_norm_(
                models[key].parameters(), clip, error_if_nonfinite=True
            )
        )
        if norm == 0:
            raise FloatingPointError(f"Zero accumulated gradient in {key}")
        norms[key] = norm
    return norms


def snapshot_params(models, active):
    return {
        k: {n: w.detach().clone() for n, w in models[k].named_parameters()}
        for k in active
    }


@torch.no_grad()
def updates(models, before):
    stats = {}
    for key, values in before.items():
        params = dict(models[key].named_parameters())
        check_tensor_list(params, key + " parameter")
        delta = (
            torch.stack([(w - values[n]).square().sum() for n, w in params.items()])
            .sum()
            .sqrt()
        )
        if not bool(torch.isfinite(delta)) or float(delta) == 0:
            raise FloatingPointError("No valid weight update in " + key)
        stats[key] = float(delta)
    return stats


def check_modes(models, phase):
    active = train.active_names(models, phase)
    expected = set(KEYS) if phase == 2 else {"encoder", "decoder"}
    if set(active) != expected:
        raise RuntimeError("Wrong active modules")
    if any(
        w.dtype != torch.float32
        for module in models.values()
        for w in module.parameters()
    ):
        raise RuntimeError("FP32 required")
    return active


def write_window(stream, record):
    stream.write(json.dumps(record, allow_nan=False) + "\n")
    stream.flush()


def finish_stats(stats, windows, log):
    # Only numeric measurements belong in the finiteness check.
    if not np.isfinite(list(stats.values())).all():
        raise FloatingPointError("Invalid epoch metrics")
    return dict(
        stats,
        sample_order=a.digest([w["scenes"] for w in windows]),
        window_log=log.with_suffix(".jsonl").name,
    )


def epoch(models, loader, device, args, phase, opts, folder, e):
    active = check_modes(models, phase)
    train.set_train_mode(models, True, active)
    loss_fn = (d.FP32Losses() if phase == 1 else exp.exp.AblationLoss("R5")).to(device)
    chunk = args.accumulation_steps
    if len(loader) != 1024 or len(loader) % chunk or args.amp:
        raise ValueError("Invalid pilot")
    history = defaultdict(list)
    windows = []
    start_weights = snapshot_params(models, active)
    torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / f"e{e}_{uuid4().hex[:10]}"
    scenes = []
    current = None
    batch = 0
    counters = []

    def tracked_cc(x, y):
        return stable_cc(x, y, counters)

    try:
        with log.with_suffix(".jsonl").open(
            "x", encoding="utf8"
        ) as stream, patch.object(d, "fp32_cc", tracked_cc):
            for batch, (o, s, mask, ids) in enumerate(loader, 1):
                current = str(ids[0])
                if (batch - 1) % chunk == 0:
                    scenes = []
                    for k in active:
                        opts[k].zero_grad(set_to_none=True)
                scenes.append(current)
                o, s, mask = (
                    t.to(device, dtype=torch.float32, non_blocking=True)
                    for t in (o, s, mask)
                )
                with torch.autocast("cuda", enabled=False):
                    total, parts = pilot.forward_loss(
                        models, loss_fn, o, s, mask, phase, args
                    )
                check_tensor_list(dict(loss=total, **parts), "forward")
                (total / chunk).backward()
                gradients(models, active)
                for k, v in dict(loss=total, **parts).items():
                    history[k].append(float(v.detach()))
                if batch % chunk == 0:
                    norms = clip_checked(models, active, args.clip_grad)
                    before = snapshot_params(models, active)
                    for k in active:
                        opts[k].step()
                    deltas = updates(models, before)
                    windows.append(
                        dict(
                            step=batch // chunk,
                            scenes=list(scenes),
                            grad_l2=norms,
                            update_l2=deltas,
                        )
                    )
                    write_window(stream, windows[-1])
                if batch % args.print_every == 0 or batch in (1, len(loader)):
                    print(
                        args.run_name,
                        e,
                        batch,
                        "loss",
                        round(np.mean(history["loss"][-args.print_every :]), 6),
                        "steps",
                        len(windows),
                        flush=True,
                    )
        if len(windows) != 128 or (phase == 2 and loss_fn.count != len(loader)):
            raise RuntimeError("Incomplete epoch")
        stats = {k: float(np.mean(v)) for k, v in history.items()}
        # pilot.forward_loss calls cc on Detail, then Base, once per scene.
        fractions = torch.stack(counters).view(len(loader), 2, 2)
        for idx, key in enumerate(("detail", "base")):
            stats[key + "_cc_inactive_fraction"] = float(fractions[:, idx, 0].mean())
            stats[key + "_cc_zero_scenes"] = int((fractions[:, idx, 1] > 0).sum())
        if phase == 2:
            stats.update(
                {k: float(v / loss_fn.count) for k, v in loss_fn.stats.items()}
            )
        net = updates(models, start_weights)
        for k in active:
            for field in ("grad_l2", "update_l2"):
                values = [w[field][k] for w in windows]
                stats[f"{k}_{field}_min"] = min(values)
                stats[f"{k}_{field}_mean"] = float(np.mean(values))
            stats[k + "_net_update_l2"] = net[k]
        stats.update(
            seconds=perf_counter() - start,
            peak_mib=torch.cuda.max_memory_allocated(device) / 2**20,
            optimizer_steps=len(windows),
            skipped=0,
        )
        return finish_stats(stats, windows, log)
    except Exception as error:
        failure = log.with_suffix(".failure.json")
        p.write(
            failure,
            dict(
                arm=args.run_name,
                epoch=e,
                batch=batch,
                scene=current,
                window=scenes,
                successful_steps=len(windows),
                error=repr(error),
            ),
        )
        print("Aborted; no checkpoint for this epoch", failure, flush=True)
        raise


def restore(state, models, opts, sched, gen):
    if state["args"]["amp"] or state.get("scaler"):
        raise ValueError("Cannot inherit AMP state")
    train.load_model_weights(models, state)
    for k in opts:
        opts[k].load_state_dict(state["optimizers"][k])
        sched[k].load_state_dict(state["schedulers"][k])
    d.restore(state["rng"], gen)


def verify(state):
    if state.get("scaler") or state["args"]["amp"]:
        raise ValueError("Wrong precision")
    if set(state["optimizers"]) != set(KEYS) or [
        r["epoch"] for r in state["history"]
    ] != list(range(1, state["epoch"] + 2)):
        raise ValueError("Incomplete checkpoint")
    for row in state["history"]:
        if row["optimizer_steps"] != 128 or row["skipped"]:
            raise ValueError("Invalid update count")
        active = KEYS if row["epoch"] == 3 else ("encoder", "decoder")
        for key in active:
            for metric in ("grad_l2_min", "update_l2_min", "net_update_l2"):
                value = row[key + "_" + metric]
                if not np.isfinite(value) or value <= 0:
                    raise ValueError(f"Invalid {key} {metric}")
    for key, op in state["optimizers"].items():
        steps = (
            128 * (state["epoch"] + 1)
            if key in ("encoder", "decoder")
            else 128 * int(state["epoch"] == 2)
        )
        values = list(op["state"].values())
        for moment in ("exp_avg", "exp_avg_sq"):
            if values:
                check_tensor_list(
                    {str(i): z[moment] for i, z in enumerate(values)},
                    key + " " + moment,
                )
        if steps and (not values or any(int(z["step"]) != steps for z in values)):
            raise ValueError("Optimizer step mismatch " + key)
        if steps and not any(bool(z["exp_avg_sq"].any()) for z in values):
            raise ValueError("Zero second moment " + key)


def fit(root, args, pairs, m, spec, device):
    token = a.digest(spec)
    save_once(root / "protocol.json", spec)
    manifest = root / "train_split.json"
    save_once(manifest, pilot.selected(m, "train", spec["train_ids"]))
    for arm, e in pilot.STAGES:
        path = d.ckpt(root, arm, e)
        args.run_name = arm
        args.output_dir = root
        if not path.exists():
            train.seed_everything(42)
            loader, gen = d.make_loader(pairs, args)
            models = pilot.build(device)
            opts = train.make_optimizers(models, args)
            sched = train.make_schedulers(opts, args)
            history = []
            if e > 1:
                parent = pilot.load(root, "shared", e - 1, token)
                verify(parent)
                restore(parent, models, opts, sched, gen)
                history = parent["history"]
            phase = 1 if e < 3 else 2
            if phase == 2:
                train.seed_everything(42)
                gen.manual_seed(42)
            stats = epoch(models, loader, device, args, phase, opts, path.parent, e)
            for k in train.active_names(models, phase):
                sched[k].step()
                for g in opts[k].param_groups:
                    g["lr"] = max(g["lr"], args.min_lr)
            history.append(
                dict(
                    epoch=e,
                    arm=arm,
                    probe4666=pilot.monitor(models, m, arm, device),
                    **stats,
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
            )
            verify(state)
            d.snapshot(path, state)
            del state, models, opts, sched
        saved = pilot.load(root, arm, e, token)
        verify(saved)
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
                    pilot.N,
                )
            ]
        )
        print("Ready", path, flush=True)


def distance(left, right):
    result = {}
    for name, key in KEYS.items():
        x, y = left[key], right[key]
        diffs = [(x[k].cpu().double() - y[k].cpu().double()) for k in x]
        norm = float(sum(z.square().sum() for z in diffs).sqrt())
        if not np.isfinite(norm):
            raise ValueError("Non-finite checkpoint: " + name)
        result[name] = dict(
            changed=sum(bool(z.any()) for z in diffs),
            tensors=len(diffs),
            l2=norm,
            max_abs=max(float(z.abs().max()) for z in diffs),
        )
    return result


def audit_weights(root, spec):
    token = a.digest(spec)
    if p.read(root / "protocol.json") != spec:
        raise ValueError("Protocol mismatch")
    states = {arm: pilot.load(root, arm, e, token) for arm, e in pilot.STAGES[1:]}
    for state in states.values():
        verify(state)
    if (
        states["J2"]["history"][-1]["sample_order"]
        != states["J3"]["history"][-1]["sample_order"]
    ):
        raise ValueError("Phase II sample order differs")
    reports = {}
    for left, right in [("shared", "J2"), ("shared", "J3"), ("J2", "J3")]:
        report = distance(states[left], states[right])
        reports[left + "_vs_" + right] = report
        print(
            left,
            right,
            "L2",
            {k: round(v["l2"], 8) for k, v in report.items()},
            flush=True,
        )
    save_once(root / "weight_audit.json", reports)
    for arm in ("J2", "J3"):
        if any(v["changed"] == 0 for v in reports["shared_vs_" + arm].values()):
            raise RuntimeError("No E3 parameter change in " + arm)
    if not reports["J2_vs_J3"]["detail_fuse"]["changed"]:
        raise RuntimeError("J2/J3 DetailFuse identical. Reject quality comparison.")
    return reports


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "mode", choices=["check", "smoke", "train", "audit", "evaluate", "all"]
    )
    cli.add_argument("--device", choices=["cuda"], required=True)
    cli.add_argument("--metric-profile", choices=["paper"], required=True)
    args = cli.parse_args()
    configure()
    device = d.cuda_device(args.device)
    cfg, pairs, m, spec = protocol(device)
    root = ROOT / a.digest(spec)[:12]
    print(
        root,
        spec["device"]["name"],
        spec["precision"],
        "train",
        len(pairs),
        "dev",
        len(spec["pilot"]),
        flush=True,
    )
    if args.mode == "check":
        return
    with patch.multiple(pilot, OUT=OUT, entry=entry, code_stats=code_stats):
        if args.mode == "smoke":
            return pilot.evaluate(root, m, spec, device, True)
        if args.mode in ("train", "all"):
            fit(root, cfg, pairs, m, spec, device)
        audit_weights(root, spec)
        if args.mode in ("evaluate", "all"):
            pilot.evaluate(root, m, spec, device)


if __name__ == "__main__":
    main()
