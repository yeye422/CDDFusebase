"""Scratch C0 train8000. Original phase I followed by P6-D1-D D3."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader

import cddfuse_p6d1d as d3
from run_cddfuse_bscr import a, b, d, p, save_once, train
from cddfuse_lwpd_amp import FP32Losses, fp32_cc

ROOT = Path("models/c0_d3_full_v1")
BASE = d.control.MODEL_ROOT / "seed42" / "epoch_016.pth"
BASE_SHA = "f37184095f2ced2d7e20c555369392eb50d39bf1b1fd5d742f4da94429fdc0b9"


class D3Loss(FP32Losses):
    def fusion_old(self, optical, sar, generated, sar_valid, stage2_gradient_weight):
        # Identical to the short pilot, without its training-only VJP probes.
        with torch.autocast("cuda", enabled=False):
            o, s, y = optical.float(), sar.float(), generated.float()
            valid = sar_valid > 0.5
            g = self.sobel(y)
            with torch.no_grad():
                left, right = self.sobel(o), self.sobel(s)
                inside = valid & (g > left) & (g < right)
                alpha = torch.where(
                    inside, d3.FIXED, d3.coherence(s, valid, self.sobel)
                )
            li = (y - torch.where(valid, torch.maximum(o, s), o)).abs().mean()
            grad = d3.interval(g, left, right, valid, "C4", alpha)[0].mean()
            return li + stage2_gradient_weight * grad, li, grad


def protocol(device):
    args = d.control.control_args()
    if (
        p.sha(p.MANIFEST) != p.SPLIT_SHA
        or p.sha(BASE) != BASE_SHA
        or d3.FIXED != 0.8662
    ):
        raise ValueError("Changed baseline, split or D3")
    splits, m = d.manifest_pairs(p.DATA, p.MANIFEST)
    d.validate_manifest_splits(m)
    if tuple(len(splits[k]) for k in ("train", "val", "test")) != (8000, 1000, 1000):
        raise ValueError("Unexpected QXS split")
    config = p.read(BASE.parent / "config.json")
    recipe = json.loads(json.dumps(vars(args), default=str))
    for k, v in recipe.items():
        if config.get(k) != v and not (
            isinstance(getattr(args, k), Path)
            and Path(config[k]).resolve() == Path(v).resolve()
        ):
            raise ValueError("Baseline recipe mismatch: " + k)
    if (
        args.init_checkpoint,
        args.resume,
        args.phase1_epochs,
        args.epochs,
        args.seed,
        args.amp,
        args.accumulation_steps,
        args.stage2_gradient_weight,
        args.decomp_weight,
    ) != ("none", None, 4, 16, 42, True, 8, 10, 2):
        raise ValueError("Unexpected schedule")
    args.output_dir = ROOT
    recipe["output_dir"] = ROOT.as_posix()
    spec = dict(
        recipe=recipe,
        device=d.device_identity(device),
        split=p.SPLIT_SHA,
        baseline=BASE.as_posix(),
        baseline_sha=BASE_SHA,
        loss="C0 phase I / D3 phase II",
        fixed=d3.FIXED,
        code={
            Path(f).name: p.sha(f)
            for f in (
                __file__,
                train.__file__,
                d.full.__file__,
                d.__file__,
                d.control.__file__,
                "net.py",
                "utils/dataset_os.py",
                "utils/loss.py",
                "cddfuse_lwpd_amp.py",
                "cddfuse_p6d1c.py",
                d3.__file__,
            )
        },
    )
    args.output_dir = ROOT / a.digest(spec)[:12]
    args.stage2_loss = "P6-D1-D D3"
    return args, splits, spec


def audit(path, n, token):
    state = d.load_state(path)
    if (state["token"], state["epoch"], len(state["history"])) != (token, n - 1, n):
        raise ValueError("Unexpected checkpoint")
    for j, row in enumerate(state["history"], 1):
        if (
            row["epoch"] != j
            or row["phase"] != (1 if j <= 4 else 2)
            or not 0 < row["train"]["optimizer_steps"] <= 1000
        ):
            raise ValueError("Invalid epoch history")
    for k, key in b.KEYS.items():
        expected = n if k in ("encoder", "decoder") else max(0, n - 4)
        if state["schedulers"][k]["last_epoch"] != expected:
            raise ValueError("Wrong scheduler " + k)
        if any(not torch.isfinite(v).all() for v in state[key].values()):
            raise ValueError("Non-finite weights " + k)
    return state


def run(args, splits, spec, device, mode):
    folder = args.output_dir / args.run_name
    token = a.digest(spec)
    paths = [folder / f"epoch_{n:03d}.pth" for n in range(1, 17)]
    done = sum(x.exists() for x in paths)
    if any(not x.exists() for x in paths[:done]):
        raise ValueError("Non-contiguous checkpoints")
    print("C0+D3", folder, spec["device"]["name"], "completed", done, flush=True)
    if done and p.read(folder / "protocol.json") != spec:
        raise ValueError("Resume protocol mismatch")
    state = audit(paths[done - 1], done, token) if done else None
    if mode == "check":
        return
    if mode == "audit" and done < 16:
        raise ValueError("Missing E16")
    save_once(folder / "protocol.json", spec)
    if done < 16:
        train.seed_everything(args.seed)
        loader, gen = d.make_loader(splits["train"], args)
        val = DataLoader(
            d.full.FullImageDataset(
                splits["val"],
                patch_size=args.patch_size,
                training=False,
                augment=False,
                invalid_threshold=args.invalid_threshold,
                min_valid_fraction=args.min_valid_fraction,
            ),
            batch_size=1,
            pin_memory=True,
        )
        models = train.build_models(device, args.variant)
        train.configure_trainability(models, args.training_policy)
        loss = D3Loss().to(device)
        opts = train.make_optimizers(models, args)
        sched = train.make_schedulers(opts, args)
        scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)
        history = []
        if state is not None:
            train.load_model_weights(models, state)
            for k in opts:
                opts[k].load_state_dict(state["optimizers"][k])
                sched[k].load_state_dict(state["schedulers"][k])
            scaler.load_state_dict(state["scaler"])
            history = state["history"]
            d.restore(state["rng"], gen)
        for n in range(done + 1, 17):
            phase = 1 if n <= 4 else 2
            print(f"C0+D3 E{n}/16 phase {phase}", flush=True)
            with patch.object(train, "cc", fp32_cc):
                tr = d.full.full_image_epoch(
                    models, loss, loader, device, phase, args, opts, scaler
                )
                va = d.full.full_image_epoch(models, loss, val, device, phase, args)
            if (
                not tr["optimizer_steps"]
                or not np.isfinite([*tr.values(), *va.values()]).all()
            ):
                raise FloatingPointError("Invalid epoch statistics")
            for k in train.active_names(models, phase):
                sched[k].step()
                for group in opts[k].param_groups:
                    group["lr"] = max(group["lr"], args.min_lr)
            history.append(
                dict(
                    epoch=n,
                    phase=phase,
                    train=tr,
                    val=va,
                    skipped=1000 - tr["optimizer_steps"],
                )
            )
            d.snapshot(
                paths[n - 1],
                dict(
                    token=token,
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
            state = audit(paths[n - 1], n, token)
            print("Saved", paths[n - 1], tr["loss"], va["loss"], flush=True)
    raw = folder / "history.json"
    save_once(raw, state["history"])
    entry = b.guard.pilot.entry(
        "QXS-C0-D3-FULL-" + token[:12],
        "E16",
        "train",
        paths[-1],
        p.MANIFEST,
        folder,
        folder / "protocol.json",
        raw,
        8000,
    )
    entry["method"] = "C0+D3 train8000 full-image AMP 4+12 scratch"
    d.register_many([entry])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["check", "train", "audit"])
    cli.add_argument("--device", required=True, choices=["cuda"])
    options = cli.parse_args()
    device = d.cuda_device(options.device)
    run(*protocol(device), device, options.mode)
